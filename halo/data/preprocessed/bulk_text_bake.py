"""The raw-text bake in bulk, opted into with ``HALO_BULK_GIGATOKEN_BAKE=1``: a split encoded in one in-process call by
gigatoken (https://pypi.org/project/gigatoken/0.9.0/) over the live tokenizer's own tokenizer.json, its rows dropped and
closed in numpy and, for a ``bfd`` pack, packed as TRL's ``_pack_bfd`` packs. :func:`bulk_text_path` decides per split;
a refused split, or any split without the variable, takes the per-row path unchanged."""

from __future__ import annotations

import contextlib
import ctypes
import json
import logging
import os
import pickle
import subprocess
import sys
import threading
import weakref
from bisect import bisect_left, insort
from collections import deque
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from itertools import pairwise
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
from datasets import Dataset
from datasets.fingerprint import generate_random_fingerprint
from datasets.table import InMemoryTable
from tokenizers import Tokenizer as BackendTokenizer
from transformers import PreTrainedTokenizerBase
from transformers.models.auto.tokenization_auto import TOKENIZER_MAPPING_NAMES
from transformers.tokenization_utils_tokenizers import TokenizersBackend

from halo.data.pipeline.coordinated_map import resolve_map_num_proc
from halo.data.pipeline.rejected_rows import report_rejected_rows
from halo.data.preprocessed import tokenizer_file_check
from halo.data.preprocessed.tokenizer_file_check import gigatoken_family
from halo.env import env_flag
from halo.hardware import available_cpu_count
from halo.model_loading.tokenizer_backend import TOKENIZER_BACKENDS, equivalence_probes, gigatoken
from halo.runtime.ranks import is_multi_rank_run

try:
    import awkward as ak
except ImportError:  # gigatoken's own dependency: absent with it, when bulk_text_config_refusal refuses every bake
    ak = None

if TYPE_CHECKING:
    from halo.data.preprocessed.metadata import PreprocessingConfig

logger = logging.getLogger(__name__)

# Opts a raw-text bake into the bulk path; unset or false, the per-row path runs as it always did.
BULK_BAKE_ENV = "HALO_BULK_GIGATOKEN_BAKE"
# The rows TRL's ``pack_dataset`` packs as one unit (``coordinated_map._PACK_BATCH_ROWS``, the ``Dataset.map``
# default), formed over the rows the tokenize filter kept.
PACK_BLOCK_ROWS = 1000
# Text a split may hold for the bulk path, whose ids stay in memory: past it the per-row map streams to disk.
BULK_MAX_TEXT_BYTES = 4 << 30
# Documents of the split transformers encodes as a check on the bulk encoder, spread over the split; longer ones are
# passed over, so the check stays a small share of the bake.
_CHECKED_DOCUMENTS = 16
_CHECKED_DOCUMENT_MAX_BYTES = 1 << 15
# The longest kept document up to this size is checked too, so a long document is never left out of the check.
_LONGEST_CHECKED_DOCUMENT_BYTES = 1 << 18
# How long the bake waits for its tokenizer.json check (about a second on the reference rows) before it loads the
# tokenizer through transformers itself.
_REPORT_TIMEOUT_SECONDS = 120
# tokenizer_config.json keys transformers takes without changing what its call encodes with add_special_tokens=False
# (the special tokens among them are checked against tokenizer.json, split_special_tokens only when false).
_INERT_CONFIG_KEYS = frozenset(
    {
        *("tokenizer_class", "backend", "model_max_length", "processor_class", "clean_up_tokenization_spaces"),
        *("fix_mistral_regex", "split_special_tokens", "response_template", "chat_template", "model_input_names"),
        *("padding_side", "truncation_side", "added_tokens_decoder", "extra_special_tokens"),
        *("additional_special_tokens", "bos_token", "eos_token", "unk_token", "sep_token", "pad_token"),
        *("cls_token", "mask_token"),
    }
)
# The class names transformers loads a tokenizer.json alone as.
_BACKEND_CLASSES = ("TokenizersBackend", "PreTrainedTokenizerFast")
_NOT_GIGATOKEN_FAMILY = "gigatoken encodes byte-level BPE and byte-fallback BPE models only"
_SPECIAL_TOKEN_KEYS = ("bos_token", "eos_token", "unk_token", "sep_token", "pad_token", "cls_token", "mask_token")
# Check code points RE2 leaves unassigned and U+0295, reclassified from Ll to Lo in Unicode 17. The latter can
# change a case-sensitive split even several letters later, allowing a byte-level merge across the old boundary.
_UNICODE_DRIFT = r"[^\p{L}\p{M}\p{N}\p{P}\p{S}\p{Z}\p{C}]|\x{0295}"
# A list column's chunk holds at most this many values, so its int32 offsets cannot overflow.
_MAX_CHUNK_VALUES = (1 << 31) - 1
# glibc's mallopt M_TRIM_THRESHOLD and M_TOP_PAD: (option, padded, glibc's default).
# Encoders bulk_encoder_build built ahead of bulk_text_path, each kept for its tokenizer.
_built_encoders: weakref.WeakKeyDictionary[Any, Any] = weakref.WeakKeyDictionary()
_GLIBC_HEAP = ((-1, 1 << 30, 128 << 10), (-2, 256 << 20, 0))
_PADDED_HEAP_ENV = {"MALLOC_TRIM_THRESHOLD_": str(1 << 30), "MALLOC_TOP_PAD_": str(256 << 20)}


def bulk_bake_requested() -> bool:
    """Whether :data:`BULK_BAKE_ENV` opts this process's raw-text bakes into the bulk path."""
    return env_flag(BULK_BAKE_ENV)


def bulk_text_config_refusal(config: PreprocessingConfig) -> str | None:
    """Why ``config`` keeps the per-row map whatever the tokenizer, or None."""
    if not bulk_bake_requested():
        return f"{BULK_BAKE_ENV} is not set"
    if gigatoken is None:
        return "gigatoken is not installed"
    if config.mode != "text" or config.is_vlm:
        return "only a raw-text bake encodes in bulk"
    if config.train_on_completions_only:
        return "completion-only labels are masked per row"
    if config.reasoning_effort_field:
        return "a reasoning effort column renders per row"
    if config.pack_sequences and config.packing_strategy != "bfd":
        return f"packing_strategy {config.packing_strategy!r} packs in map workers; the bulk path packs bfd only"
    if config.tokenizer_backend not in TOKENIZER_BACKENDS:
        return f"unknown tokenizer_backend {config.tokenizer_backend!r}"
    overrides = [knob for knob in ("pad_token", "eos_token", "bos_token", "chat_template") if getattr(config, knob)]
    if overrides:
        return f"the tokenizer is overridden ({', '.join(overrides)})"
    if is_multi_rank_run():
        return "a multi-rank run coordinates its maps across ranks"
    return None


def bulk_text_refusal(dataset: Dataset, tokenizer: Any, config: PreprocessingConfig) -> str | None:
    """Why ``dataset`` keeps the per-row map under ``tokenizer`` and ``config``, or None: a fast tokenizer whose call
    is transformers' own, specials matched as tokens, and a string text column small enough to hold in memory."""
    return bulk_text_config_refusal(config) or _tokenizer_refusal(tokenizer) or _text_refusal(dataset, config)


def _tokenizer_refusal(tokenizer: Any) -> str | None:
    kind = type(tokenizer)
    if not isinstance(tokenizer, TokenizersBackend):
        return f"{kind.__name__} is not a fast (tokenizers-backed) tokenizer"
    if (
        kind.__call__ is not PreTrainedTokenizerBase.__call__
        or kind._encode_plus is not TokenizersBackend._encode_plus
    ):
        return f"{kind.__name__} encodes through a call of its own"
    if tokenizer.split_special_tokens:
        return "split_special_tokens encodes special tokens as text"
    if not gigatoken_family(tokenizer.backend_tokenizer):
        return _NOT_GIGATOKEN_FAMILY
    return None


def _text_refusal(dataset: Dataset, config: PreprocessingConfig) -> str | None:
    if config.text_field not in dataset.column_names:
        return f"the split has no {config.text_field!r} column"
    column = dataset.data.column(config.text_field)
    if not (pa.types.is_string(column.type) or pa.types.is_large_string(column.type)):
        return f"the {config.text_field!r} column is {column.type}, not text"
    if dataset._indices is not None:
        return "the split is an index mapping over its table"
    if column.nbytes > BULK_MAX_TEXT_BYTES:
        return f"the split's text ({column.nbytes} bytes) is past the in-memory bound {BULK_MAX_TEXT_BYTES}"
    return None


class LoadingTokenizer:
    """The tokenizer ``load`` returns, for a bake the bulk path may take, loaded through transformers only when needed
    (:meth:`loaded`, which any attribute and the per-row path take). Meanwhile this process builds gigatoken's encoder
    from ``tokenizer_file`` (:meth:`file_encoder`) and encodes with it, while a child process loads the file with
    tokenizers alone and spot-checks it (:mod:`tokenizer_file_check`). The file encoder's ids stand on that report
    and on the directory's files proving transformers would load the tokenizer as the file alone
    (:func:`_files_refusal`); else the tokenizer is loaded through transformers. glibc's heap is padded until then
    (:func:`_pad_glibc_heap`)."""

    def __init__(self, load: Callable[[], Any], tokenizer_file: str) -> None:
        self._load, self._file, self._tokenizer, self._encoder, self._sent = load, tokenizer_file, None, None, None
        self.directory = os.path.dirname(tokenizer_file)
        self._refusal, self._declared = _files_refusal(self.directory)
        _pad_glibc_heap(True)
        script = [sys.executable, tokenizer_file_check.__file__, tokenizer_file]
        # The child's own glibc heap padded as this one's is, and its probe encode on every CPU it may use.
        env = {**_PADDED_HEAP_ENV, **os.environ, "TOKENIZERS_PARALLELISM": "true"}
        self._process = subprocess.Popen(script, stdin=subprocess.PIPE, stdout=subprocess.PIPE, env=env)

    def loaded(self) -> Any:
        if self._tokenizer is None:
            self._process.kill()  # loaded here, its report is not needed
            _pad_glibc_heap(False)
            self._tokenizer = self._load()
        return self._tokenizer

    def file_encoder(self) -> Any | None:
        """gigatoken's encoder of the tokenizer file, or None when gigatoken cannot load it."""
        if self._encoder is None:
            assert gigatoken is not None  # made only for a bake bulk_text_config_refusal admits
            try:
                with open(self._file, "rb") as handle:  # bytes: no decode to str and back to UTF-8 for gigatoken
                    self._encoder = gigatoken.Tokenizer.from_json(handle.read())
            except (OSError, RuntimeError):  # gigatoken refuses a tokenizer with a RuntimeError
                self._encoder = False
        return self._encoder or None

    def send(self, documents: list[str]) -> None:
        """The spot check's probes and ``documents`` to the child process, on a thread that collects its report."""
        if self._sent is None:
            specials = SimpleNamespace(all_special_tokens=self._declared.get("specials", []), chat_template=None)
            probes = pickle.dumps([*equivalence_probes(specials), *documents])
            self._sent = threading.Thread(target=self._collect, args=(probes,), daemon=True)
            self._sent.start()

    def _collect(self, probes: bytes) -> None:
        try:
            self._output = self._process.communicate(probes, timeout=_REPORT_TIMEOUT_SECONDS)[0]
        except (OSError, subprocess.TimeoutExpired):
            self._process.kill()
            self._output = b""

    def report(self, documents: list[str]) -> dict:
        """The check's ``refusal`` (None when the file encoder may stand), the ``eos_token_id`` transformers would
        give, and the spot check's ``probes`` and ``expected`` ids (:meth:`send`)."""
        self.send(documents)
        assert self._sent is not None
        self._sent.join()
        _pad_glibc_heap(False)
        # The child checked only the first split. Later splits need their own probes against the live tokenizer.
        output, self._output = self._output, None
        if output is None:
            return {"refusal": "the file check already served another split"}
        try:
            checked = pickle.loads(output)
        except (pickle.UnpicklingError, EOFError):
            return {"refusal": f"tokenizer_file_check.py exited {self._process.returncode} with no report"}
        refusal = self._refusal or _checked_file_refusal(self._declared, checked)
        names = {token["content"]: index for index, token in checked["added"].items()}
        return {"refusal": refusal, "eos_token_id": names.get(self._declared.get("eos")), **checked}

    def __getattr__(self, name: str) -> Any:
        if name.startswith("_"):
            raise AttributeError(name)
        return getattr(self.loaded(), name)


def loaded_tokenizer(tokenizer: Any) -> Any:
    """``tokenizer``, or the tokenizer a :class:`LoadingTokenizer` loads."""
    return tokenizer.loaded() if isinstance(tokenizer, LoadingTokenizer) else tokenizer


def _pad_glibc_heap(padded: bool) -> None:
    """glibc's heap padded (or back to glibc's defaults): grown 256 MiB at a time and trimmed only past 1 GiB free,
    as gigatoken's build grows and frees it many times over; by default glibc hands any 128 KiB free at its top back,
    and the pages fault in again. Left alone off glibc and where the environment sets either."""
    if sys.platform != "linux" or {"MALLOC_TRIM_THRESHOLD_", "MALLOC_TOP_PAD_"} & os.environ.keys():
        return
    try:
        mallopt = ctypes.CDLL("libc.so.6").mallopt
    except (OSError, AttributeError):
        return
    for option, padding, default in _GLIBC_HEAP:
        mallopt(option, padding if padded else default)


def _json_file(directory: str, name: str) -> Any:
    path = os.path.join(directory, name)
    if not os.path.isfile(path):
        return None
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def _files_refusal(directory: str) -> tuple[str | None, dict]:
    """Why transformers might load the tokenizer in ``directory`` as other than its tokenizer.json alone, or None,
    with what the files declare: ``eos``, the special tokens (``specials``) transformers adds unless tokenizer.json
    holds them, and tokenizer_config's ``decoder`` (added_tokens_decoder). Refused: an added_tokens.json or
    tokenizer.model; a tokenizer_config.json missing, naming a class other than TokenizersBackend (or its
    PreTrainedTokenizerFast alias), setting fix_mistral_regex or split_special_tokens, or any key outside
    :data:`_INERT_CONFIG_KEYS`; a config.json with an ``auto_map`` or a model type transformers maps to another
    tokenizer class; a legacy special-token merge or extra tokens redefining built-in names."""
    files = os.listdir(directory)
    if "added_tokens.json" in files or "tokenizer.model" in files:
        return "the directory holds an added_tokens.json or tokenizer.model", {}
    config, model = _json_file(directory, "tokenizer_config.json"), _json_file(directory, "config.json") or {}
    if not isinstance(config, dict) or not isinstance(model, dict):
        return "no tokenizer_config.json", {}
    if unknown := sorted(config.keys() - _INERT_CONFIG_KEYS):
        return f"tokenizer_config.json sets {unknown}", {}
    if config.get("tokenizer_class") not in _BACKEND_CLASSES or config.get("fix_mistral_regex"):
        return f"tokenizer_config.json names {config.get('tokenizer_class')!r} or fixes the Mistral regex", {}
    if config.get("split_special_tokens") or "auto_map" in model:
        return "split_special_tokens or an auto_map", {}
    if TOKENIZER_MAPPING_NAMES.get(model.get("model_type")) not in (None, *_BACKEND_CLASSES):
        return f"transformers maps model type {model.get('model_type')!r} to its own tokenizer class", {}
    # Transformers ignores the sidecar when the decoder key exists (even if empty).
    # Otherwise let its legacy merge resolve overrides, including an explicitly cleared EOS.
    if "added_tokens_decoder" not in config and "special_tokens_map.json" in files:
        return "transformers merges special_tokens_map.json", {}
    if config.get("extra_special_tokens") and config.get("additional_special_tokens"):
        return "both legacy and current extra special tokens", {}
    extra = config.get("extra_special_tokens") or config.get("additional_special_tokens") or ()
    if isinstance(extra, dict):
        if not extra.keys().isdisjoint(_SPECIAL_TOKEN_KEYS):
            return "named extra tokens redefine built-in special tokens", {}
        extra = extra.values()
    specials = [_content(config[key]) for key in _SPECIAL_TOKEN_KEYS if config.get(key)]
    specials.extend(_content(token) for token in extra)
    decoder = {int(index): token for index, token in (config.get("added_tokens_decoder") or {}).items()}
    eos = _content(config["eos_token"]) if config.get("eos_token") else None
    return None, {"eos": eos, "specials": specials, "decoder": decoder}


def _content(token: Any) -> str:
    return token["content"] if isinstance(token, dict) else token


def _checked_file_refusal(declared: dict, checked: dict) -> str | None:
    """Why tokenizer.json (``checked``, the child's report) does not already hold what the files declare
    (``declared``), so transformers would add or change tokens as it loads, or None."""
    if not checked["family"]:
        return _NOT_GIGATOKEN_FAMILY
    if checked["padded"]:
        return "tokenizer.json sets truncation or padding"
    names = {token["content"] for token in checked["added"].values()}
    if missing := sorted(set(declared["specials"]) - names):
        return f"transformers would add special tokens tokenizer.json lacks: {missing[:5]}"
    if any(checked["added"].get(index) != token for index, token in declared["decoder"].items()):
        return "tokenizer_config.json's added_tokens_decoder differs from tokenizer.json's added tokens"
    return None


def bulk_text_path(dataset: Dataset, tokenizer: Any, config: PreprocessingConfig, split_name: str) -> Any | None:
    """gigatoken's encoder (:func:`build_bulk_encoder`) when ``split_name`` takes the bulk path, else None, the refusal
    logged once: a WARNING when the variable asked for the bulk path, so the per-row fallback is never silent, DEBUG
    otherwise. A tokenizer gigatoken cannot load is refused. A :class:`LoadingTokenizer`'s file encoder is taken
    while it loads, the tokenizer's own checks left to :func:`encode_documents`."""
    if isinstance(tokenizer, LoadingTokenizer):
        refusal = bulk_text_config_refusal(config) or _text_refusal(dataset, config)
        if refusal is None and (encoder := tokenizer.file_encoder()) is not None:
            return encoder
        tokenizer = tokenizer.loaded()
    refusal = bulk_text_refusal(dataset, tokenizer, config)
    if refusal is None:
        try:
            built = _built_encoders.pop(tokenizer, None)
            return built if built is not None else build_bulk_encoder(tokenizer)
        except RuntimeError as error:  # e.g. "Byte remapping failed": a byte-level vocab missing a single-byte token
            refusal = f"gigatoken cannot load the tokenizer ({error})"
    if bulk_bake_requested():
        _warn_row_by_row(split_name, refusal)
    else:
        logger.debug(f"Tokenizing the {split_name} split row by row: {refusal}")
    return None


def bulk_encoder_build(tokenizer: Any) -> Callable[[], object] | None:
    """The call that builds ``tokenizer``'s bulk encoder ahead of :func:`bulk_text_path`, for the input read to make as
    it decodes (gigatoken's build holds the GIL, pyarrow's decode does not): a :class:`LoadingTokenizer`'s
    :meth:`~LoadingTokenizer.file_encoder`, else :func:`build_bulk_encoder`'s, kept for ``bulk_text_path``. None for a
    tokenizer the bulk path refuses."""
    if isinstance(tokenizer, LoadingTokenizer):
        return tokenizer.file_encoder
    if gigatoken is None or _tokenizer_refusal(tokenizer) is not None:
        return None

    def build() -> None:
        with contextlib.suppress(RuntimeError):  # gigatoken refuses it, and bulk_text_path will say so
            _built_encoders[tokenizer] = build_bulk_encoder(tokenizer)

    return build


def _warn_row_by_row(split_name: str, refusal: str) -> None:
    logger.warning(f"{BULK_BAKE_ENV}=1, but the {split_name} split is tokenized row by row: {refusal}")


def build_bulk_encoder(tokenizer: Any) -> Any:
    """gigatoken's encoder of the live backend, its truncation and padding cleared as transformers clears them."""
    backend = tokenizer.backend_tokenizer
    if backend.truncation is not None or backend.padding is not None:
        backend = BackendTokenizer.from_str(backend.to_str())
        backend.no_truncation()
        backend.no_padding()
    assert gigatoken is not None  # bulk_text_refusal refuses without it
    return gigatoken.Tokenizer.from_json(backend.to_str())


def _text_column(dataset: Dataset, text_field: str, threads: int) -> tuple[pa.Array, np.ndarray]:
    """``text_field`` as one ``large_string`` array over one data buffer (a ``string`` column's chunks cannot join past
    2 GiB of text) and its rows' int64 byte offsets: several chunks' bytes are copied together on ``threads``
    threads. A single null-free chunk is taken in place."""
    # A null slot may span arbitrary bytes, including invalid UTF-8. Empty it before discarding the validity bitmap.
    chunks = [
        chunk.fill_null("") if chunk.null_count else chunk
        for chunk in dataset.data.column(text_field).chunks
        if len(chunk)
    ]
    bounds = [_string_offsets(chunk) for chunk in chunks]
    rows = np.cumsum([0, *(len(chunk) for chunk in chunks)])
    starts = np.cumsum([0, *(int(bound[-1] - bound[0]) for bound in bounds)])
    offsets = np.empty(rows[-1] + 1, dtype=np.int64)
    offsets[-1] = starts[-1]
    data = np.empty(starts[-1], dtype=np.uint8) if len(chunks) > 1 else None

    def join(start: int, end: int) -> None:
        for index in range(start, end):
            bound = bounds[index]
            np.add(bound[:-1], starts[index] - bound[0], out=offsets[rows[index] : rows[index + 1]])
            if data is not None and starts[index + 1] > starts[index]:
                chunk_data = np.frombuffer(chunks[index].buffers()[2], dtype=np.uint8)
                data[starts[index] : starts[index + 1]] = chunk_data[bound[0] : bound[-1]]

    _parallel(join, len(chunks), threads)
    if data is not None:
        buffer = pa.py_buffer(data)
    elif starts[-1]:
        buffer = chunks[0].buffers()[2].slice(int(bounds[0][0]))
    else:
        buffer = pa.py_buffer(b"")
    return pa.LargeStringArray.from_buffers(len(offsets) - 1, pa.py_buffer(offsets), buffer), offsets


def _string_offsets(array: pa.Array) -> np.ndarray:
    """The int64 byte offsets of a string array's rows into its data buffer."""
    offsets_buffer = array.buffers()[1]
    offset_type = np.int64 if pa.types.is_large_string(array.type) else np.int32
    offsets = np.frombuffer(offsets_buffer, dtype=offset_type)[array.offset : array.offset + len(array) + 1]
    return offsets.astype(np.int64)


def _strings(array: pa.Array, offsets: np.ndarray) -> Any:
    """A null-free string array as an awkward string array over its own data buffer."""
    assert ak is not None  # gigatoken's dependency, present whenever the bulk path runs
    data_buffer = array.buffers()[2]
    data: Any = np.frombuffer(data_buffer, dtype=np.uint8) if data_buffer is not None else np.zeros(0, dtype=np.uint8)
    content = ak.contents.NumpyArray(data, parameters={"__array__": "char"})
    layout = ak.contents.ListOffsetArray(ak.index.Index64(offsets), content, parameters={"__array__": "string"})
    return ak.Array(layout)


def _encoded_lists(encoded: Any) -> tuple[np.ndarray, np.ndarray]:
    """Row offsets (int64) and ids (uint32) of the encoder's ragged output."""
    assert ak is not None  # gigatoken's dependency, present whenever the bulk path runs
    layout = ak.to_layout(encoded)
    if not isinstance(layout, ak.contents.ListOffsetArray) or not isinstance(layout.content, ak.contents.NumpyArray):
        raise TypeError(f"gigatoken returned {type(layout).__name__}, not one list of ids per document")
    return np.asarray(layout.offsets.data, dtype=np.int64), np.asarray(layout.content.data)


def _spot_documents(texts: pa.Array, offsets: np.ndarray, keep: np.ndarray, threads: int) -> list[str]:
    """The spot check's documents: a spread of the kept ones, the longest kept one up to a size bound (``offsets``
    their byte offsets), and every kept one holding a code point whose class can differ (:data:`_UNICODE_DRIFT`,
    matched on ``threads`` threads). Documents outside it are not compared."""
    sizes = np.diff(offsets)
    candidates = np.flatnonzero(keep & (sizes <= _CHECKED_DOCUMENT_MAX_BYTES))
    picked = candidates[np.linspace(0, len(candidates) - 1, min(_CHECKED_DOCUMENTS, len(candidates)), dtype=np.int64)]
    bounded = np.flatnonzero(keep & (sizes <= _LONGEST_CHECKED_DOCUMENT_BYTES))
    if len(bounded):
        picked = np.append(picked, bounded[np.argmax(sizes[bounded])])
    sensitive = np.zeros(len(texts), dtype=bool)

    def match(start: int, end: int) -> None:
        found = pc.match_substring_regex(texts.slice(start, end - start), _UNICODE_DRIFT)
        sensitive[start:end] = found.to_numpy(zero_copy_only=False)

    _parallel(match, len(texts), threads)
    picked = np.append(picked, np.flatnonzero(sensitive & keep))
    return texts.take(pa.array(picked, type=pa.int64())).to_pylist()


def _probe_ids(tokenizer: Any, documents: list[str]) -> tuple[list[str], list[list[int]]]:
    """The spot check's probes, the backend probes, every added token in context and ``documents``, with transformers'
    own ids for them."""
    added = [token.content for token in tokenizer.added_tokens_decoder.values()]
    probes = [*equivalence_probes(tokenizer), *(f"x{token}y {token}\n" for token in added), *documents]
    return probes, tokenizer(probes, add_special_tokens=False, truncation=False)["input_ids"]


def _divergence(encoder: Any, name: str, probes: list[str], expected: list[list[int]]) -> str | None:
    """Where ``encoder`` gives other ids than transformers' ``expected`` on ``probes``, or None."""
    offsets, ids = _encoded_lists(encoder.encode_batch(probes))
    for index, (text, want) in enumerate(zip(probes, expected, strict=True)):
        got = ids[offsets[index] : offsets[index + 1]].tolist()
        if got != want:
            return (
                f"the bulk encoder (gigatoken over {name}'s tokenizer.json) diverges from the tokenizer on "
                f"{text[:60]!r}: {want[:10]}... != {got[:10]}..."
            )
    return None


def _checked_encoder(tokenizer: Any, encoder: Any, documents: list[str]) -> tuple[Any, int | None, str | None]:
    """The encoder the bulk ids stand under and the tokenizer's EOS id, once the spot check passes over ``documents``
    (:func:`_probe_ids`, :func:`_divergence`); else a refusal. A :class:`LoadingTokenizer`'s file encoder stands on
    its check's report (:meth:`LoadingTokenizer.report`); refused there, the tokenizer is loaded through transformers
    here and its live backend built into the encoder."""
    if isinstance(tokenizer, LoadingTokenizer):
        from_file = encoder is tokenizer.file_encoder()
        report = tokenizer.report(documents) if from_file else {"refusal": "no file encoder"}
        if report["refusal"] is None:
            refusal = _divergence(encoder, tokenizer.directory, report["probes"], report["expected"])
            return encoder, report["eos_token_id"], refusal
        if from_file:
            logger.info(f"The bulk bake loads the tokenizer through transformers: {report['refusal']}")
        tokenizer = tokenizer.loaded()
        if from_file:
            if (refusal := _tokenizer_refusal(tokenizer)) is not None:
                return None, None, refusal
            try:
                encoder = build_bulk_encoder(tokenizer)
            except RuntimeError as error:
                return None, None, f"gigatoken cannot load the tokenizer ({error})"
    return (
        encoder,
        tokenizer.eos_token_id,
        _divergence(encoder, tokenizer.name_or_path, *_probe_ids(tokenizer, documents)),
    )


def _thread_count(config: PreprocessingConfig) -> int:
    """Threads for the numpy close and gather: the bake's worker count (``num_proc``, else ``HALO_DATASET_NUM_PROC``,
    else Halo's default), at most the CPUs the process may use."""
    return max(1, min(resolve_map_num_proc(config.num_proc), available_cpu_count()))


def _parallel(work: Callable[[int, int], None], count: int, threads: int) -> None:
    """``work(start, end)`` over ``threads`` contiguous ranges of ``range(count)``, numpy releasing the GIL."""
    bounds = np.linspace(0, count, max(1, min(threads, count)) + 1, dtype=np.int64).tolist()
    if len(bounds) <= 2:
        work(0, count)
        return
    with ThreadPoolExecutor(len(bounds) - 1) as pool:
        for future in [pool.submit(work, start, end) for start, end in pairwise(bounds)]:
            future.result()


def _close_documents(
    offsets: np.ndarray, ids: np.ndarray, eos: int | None, dtype: type[np.integer], threads: int
) -> tuple[np.ndarray, np.ndarray]:
    """Each row of contiguous ``offsets``/``ids`` with ``eos`` appended, as (int64 offsets from 0, ``dtype`` ids)."""
    rows = len(offsets) - 1
    closed = offsets - offsets[0]
    if eos is not None:
        closed = closed + np.arange(rows + 1, dtype=np.int64)
    values = np.empty(int(closed[-1]), dtype=dtype)

    def fill(start: int, end: int) -> None:
        source = ids[offsets[start] : offsets[end]]
        target = values[closed[start] : closed[end]]
        if eos is None:
            target[:] = source
            return
        ends = closed[start + 1 : end + 1] - closed[start] - 1
        tokens = np.ones(len(target), dtype=bool)
        tokens[ends] = False
        target[tokens] = source
        target[ends] = eos

    _parallel(fill, rows, threads)
    return closed, values


def _list_column(offsets: np.ndarray, values: np.ndarray, value_type: pa.DataType) -> pa.ChunkedArray:
    """A list column over int64 ``offsets`` into ``values``, chunked so each chunk's int32 offsets hold."""
    starts = [0]
    while offsets[-1] - offsets[starts[-1]] > _MAX_CHUNK_VALUES:
        end = int(np.searchsorted(offsets, offsets[starts[-1]] + _MAX_CHUNK_VALUES, side="right")) - 1
        if end == starts[-1]:
            raise OverflowError(f"Row {end} exceeds the Arrow list limit of {_MAX_CHUNK_VALUES} values")
        starts.append(end)
    starts.append(len(offsets) - 1)
    chunks = []
    for start, end in pairwise(starts):
        base = offsets[start]
        chunk_offsets = pa.array((offsets[start : end + 1] - base).astype(np.int32))
        chunk_values = pa.array(values[base : offsets[end]], type=value_type)
        chunks.append(pa.ListArray.from_arrays(chunk_offsets, chunk_values))
    return pa.chunked_array(chunks, type=pa.list_(value_type))


def encode_documents(
    dataset: Dataset, tokenizer: Any, encoder: Any, config: PreprocessingConfig, split_name: str
) -> tuple[np.ndarray, np.ndarray] | None:
    """The kept documents' ids under ``encoder`` (:func:`bulk_text_path`'s), as the per-row map and its filter leave
    them, as (int64 offsets, ids): text that is a non-empty string, encoded without special tokens, cut to
    ``max_length`` (less EOS's slot) unless packing, then closed by EOS under ``append_eos`` when the tokenizer has
    one; a document left with no id is dropped. Refuses a split that lost every row, as the filter does. The ids are
    int32, the width ``datasets`` stores ``input_ids`` at when every id fits it, else int64. None, with the per-row
    fallback's WARNING, when the tokenizer refuses or ``encoder`` diverges from it on the spot check
    (:func:`_checked_encoder`), which a :class:`LoadingTokenizer`'s forked process runs while gigatoken encodes.
    gigatoken's encode runs on its own thread pool, sized by the CPUs the process may use (``RAYON_NUM_THREADS``
    overrides it)."""
    threads = _thread_count(config)
    rows = len(dataset)
    logger.info(f"Tokenizing the {split_name} split ({rows} examples) in bulk with gigatoken...")
    if rows == 0:
        refusal = _checked_encoder(tokenizer, encoder, [])[2]
        if refusal is None:
            return np.zeros(1, dtype=np.int64), np.zeros(0, dtype=np.int32)
        _warn_row_by_row(split_name, refusal)
        return None
    texts, text_offsets = _text_column(dataset, config.text_field, threads)
    keep = text_offsets[1:] > text_offsets[:-1]
    documents = _spot_documents(texts, text_offsets, keep, threads)
    if isinstance(tokenizer, LoadingTokenizer) and encoder is tokenizer.file_encoder():
        tokenizer.send(documents)
    strings = _strings(texts, text_offsets)
    offsets, ids = _encoded_lists(encoder.encode_batch(strings))
    checked, eos_token_id, refusal = _checked_encoder(tokenizer, encoder, documents)
    if refusal is not None:
        _warn_row_by_row(split_name, refusal)
        return None
    if checked is not encoder:
        encoder = checked
        offsets, ids = _encoded_lists(encoder.encode_batch(strings))
    eos = eos_token_id if config.append_eos else None
    widest = max(encoder.vocab_size - 1, eos or 0)
    dtype = np.int32 if widest <= np.iinfo(np.int32).max else np.int64
    cap = None if config.pack_sequences else config.max_length - (eos is not None)
    lengths = np.diff(offsets)
    if cap is not None:
        np.minimum(lengths, cap, out=lengths)
    keep &= lengths + (eos is not None) > 0
    if not keep.all() or cap is not None:
        # Dropped or cut rows, compacted before the vectorized close.
        starts, sizes = offsets[:-1][keep].tolist(), lengths[keep]
        pieces = [ids[start : start + size] for start, size in zip(starts, sizes.tolist(), strict=True)]
        ids = np.concatenate(pieces) if pieces else ids[:0]
        offsets = np.zeros(len(sizes) + 1, dtype=np.int64)
        np.cumsum(sizes, out=offsets[1:])
    offsets, values = _close_documents(offsets, ids, eos, dtype, threads)
    kept_rows = len(offsets) - 1
    if rows > 0 and kept_rows == 0:
        raise ValueError(
            f"Every example in the '{split_name}' split was dropped during tokenization ({rows} → 0). The usual cause "
            f"is a wrong field name (check conversation_field / text_field) or an assistant_message_template that does "
            f"not match the rendered assistant turn, not max_length={config.max_length}. Inspect one raw example "
            "against the config."
        )
    report_rejected_rows(rows, kept_rows, f"tokenization of '{split_name}' (rows over max_length={config.max_length})")
    logger.info(f"Encoded {kept_rows} documents of the {split_name} split in bulk ({len(values)} ids)")
    return offsets, values


def bulk_tokenize(
    dataset: Dataset, tokenizer: Any, encoder: Any, config: PreprocessingConfig, split_name: str
) -> Dataset | None:
    """``tokenize_dataset``'s rows in bulk: ``input_ids`` and an all-ones ``attention_mask``, at the widths the
    per-row map's ``datasets`` writer stores (int32 ids, int8 mask). None when :func:`encode_documents` refuses."""
    encoded = encode_documents(dataset, tokenizer, encoder, config, split_name)
    if encoded is None:
        return None
    offsets, values = encoded
    ones = np.ones(len(values), dtype=np.int8)
    table = pa.table(
        {
            "input_ids": _list_column(offsets, values, pa.from_numpy_dtype(values.dtype)),
            "attention_mask": _list_column(offsets, ones, pa.int8()),
        }
    )
    return Dataset(InMemoryTable(table), fingerprint=generate_random_fingerprint())


def _bfd_bins(lengths: list[int], seq_length: int) -> list[list[int]]:
    """TRL ``_pack_bfd``'s bins over documents of ``lengths`` (each in 1..seq_length), as document indices per bin in
    creation order: documents by descending length, ties in index order (Arrow's stable sort), each into the open bin
    with the least space that holds it, bins of equal space taken first in first out, else a new bin."""
    order = sorted(range(len(lengths)), key=lengths.__getitem__, reverse=True)
    # sorted(reverse=True) keeps equal keys in their input order, as Arrow's stable descending sort does.
    spaces: list[int] = []  # distinct spaces below seq_length an open bin has, ascending
    open_bins: dict[int, deque[list[int]]] = {}
    bins: list[list[int]] = []
    for index in order:
        length = lengths[index]
        at = bisect_left(spaces, length)
        if at < len(spaces):
            space = spaces[at]
            queue = open_bins[space]
            members = queue.popleft()
            if not queue:
                del spaces[at]
        else:
            space = seq_length
            members = []
            bins.append(members)
        members.append(index)
        space -= length
        if space > 0:
            queue = open_bins.setdefault(space, deque())
            if not queue:
                insort(spaces, space)
            queue.append(members)
    return bins


def pack_bfd_truncate(
    lengths: np.ndarray, seq_length: int, block_rows: int = PACK_BLOCK_ROWS
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``coordinated_pack(strategy="bfd")`` as a plan over documents of ``lengths``: TRL's
    ``_pack_bfd(on_seq_length_overflow="truncate")`` over each ``block_rows`` documents alone. Returns the documents in
    packed order, their lengths cut to ``seq_length`` in that order, and the int64 offsets of each packed row into
    them."""
    order: list[np.ndarray] = []
    counts: list[int] = []
    for start in range(0, len(lengths), block_rows):
        block = np.minimum(lengths[start : start + block_rows], seq_length)
        nonempty = np.flatnonzero(block > 0)
        bins = _bfd_bins(block[nonempty].tolist(), seq_length)
        local = np.fromiter((index for members in bins for index in members), dtype=np.int64)
        order.append(start + nonempty[local])
        counts.extend(len(members) for members in bins)
    documents = np.concatenate(order) if order else np.zeros(0, dtype=np.int64)
    row_offsets = np.zeros(len(counts) + 1, dtype=np.int64)
    np.cumsum(counts, out=row_offsets[1:])
    return documents, np.minimum(lengths[documents], seq_length), row_offsets


def bulk_bake_packed(
    dataset: Dataset, tokenizer: Any, encoder: Any, config: PreprocessingConfig, split_name: str
) -> Dataset | None:
    """``tokenize_dataset`` then ``coordinated_pack(strategy="bfd")`` in bulk: packed ``input_ids`` (lists at the ids'
    width) with each row's document lengths in ``seq_lengths`` (lists of int32). None when :func:`encode_documents`
    refuses."""
    encoded = encode_documents(dataset, tokenizer, encoder, config, split_name)
    if encoded is None:
        return None
    offsets, values = encoded
    if len(offsets) == 1:
        raise ValueError(f"Cannot pack the {split_name} split: it has no rows.")
    seq_length = config.max_length
    documents, cut, row_offsets = pack_bfd_truncate(np.diff(offsets), seq_length)
    packed_offsets = np.zeros(len(cut) + 1, dtype=np.int64)
    np.cumsum(cut, out=packed_offsets[1:])
    packed = np.empty(int(packed_offsets[-1]), dtype=values.dtype)
    starts = offsets[documents]

    def gather(start: int, end: int) -> None:
        pieces = [
            values[at : at + size]
            for at, size in zip(starts[start:end].tolist(), cut[start:end].tolist(), strict=True)
        ]
        np.concatenate(pieces, out=packed[packed_offsets[start] : packed_offsets[end]])

    _parallel(gather, len(documents), _thread_count(config))
    table = pa.table(
        {
            "input_ids": _list_column(packed_offsets[row_offsets], packed, pa.from_numpy_dtype(packed.dtype)),
            "seq_lengths": _list_column(row_offsets, cut.astype(np.int32), pa.int32()),
        }
    )
    logger.info(f"Packed the {split_name} split into {len(row_offsets) - 1} rows in bulk (bfd)")
    return Dataset(InMemoryTable(table), fingerprint=generate_random_fingerprint())
