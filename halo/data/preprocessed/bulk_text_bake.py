"""The raw-text bake in bulk, opted into with ``HALO_BULK_GIGATOKEN_BAKE=1``: a split encoded in one in-process call by
gigatoken (https://pypi.org/project/gigatoken/0.9.0/) over the live tokenizer's own tokenizer.json, its rows dropped and
closed in numpy and, for a ``bfd`` pack, packed as TRL's ``_pack_bfd`` packs. :func:`bulk_text_path` decides per split;
a refused split, or any split without the variable, takes the per-row path unchanged."""

from __future__ import annotations

import logging
from bisect import bisect_left, insort
from collections import deque
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from itertools import pairwise
from typing import TYPE_CHECKING, Any

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
from datasets import Dataset
from datasets.fingerprint import generate_random_fingerprint
from datasets.table import InMemoryTable
from tokenizers import Tokenizer as BackendTokenizer
from tokenizers.models import BPE
from transformers import PreTrainedTokenizerBase
from transformers.tokenization_utils_tokenizers import TokenizersBackend

from halo.data.pipeline.coordinated_map import resolve_map_num_proc
from halo.data.pipeline.rejected_rows import report_rejected_rows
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
# RE2 covers the older Unicode table. Also probe the assigned Ll -> Lo change in Unicode 17:
# both encoders split on letter subclasses, so it can change a merge even in a later character.
_UNICODE_DRIFT = r"[^\p{L}\p{M}\p{N}\p{P}\p{S}\p{Z}\p{C}]|\x{0295}"
# A list column's chunk holds at most this many values, so its int32 offsets cannot overflow.
_MAX_CHUNK_VALUES = (1 << 31) - 1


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
    refusal = bulk_text_config_refusal(config)
    if refusal is not None:
        return refusal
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
    if not _gigatoken_family(tokenizer.backend_tokenizer):
        return "gigatoken encodes byte-level BPE and byte-fallback BPE models only"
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


def _gigatoken_family(backend: BackendTokenizer) -> bool:
    """A BPE model gigatoken encodes: byte-level (a ``ByteLevel`` pre-tokenizer) or with byte fallback."""
    model = backend.model
    if not isinstance(model, BPE):
        return False
    if model.byte_fallback:
        return True
    pre_tokenizer = backend.pre_tokenizer
    return pre_tokenizer is not None and b'"ByteLevel"' in pre_tokenizer.__getstate__()


def bulk_text_path(dataset: Dataset, tokenizer: Any, config: PreprocessingConfig, split_name: str) -> Any | None:
    """gigatoken's encoder (:func:`build_bulk_encoder`) when ``split_name`` takes the bulk path, else None, the refusal
    logged once: a WARNING when the variable asked for the bulk path, so the per-row fallback is never silent, DEBUG
    otherwise. A tokenizer gigatoken cannot load is refused."""
    refusal = bulk_text_refusal(dataset, tokenizer, config)
    if refusal is None:
        try:
            return build_bulk_encoder(tokenizer)
        except RuntimeError as error:  # e.g. "Byte remapping failed": a byte-level vocab missing a single-byte token
            refusal = f"gigatoken cannot load the tokenizer ({error})"
    if bulk_bake_requested():
        _warn_row_by_row(split_name, refusal)
    else:
        logger.debug(f"Tokenizing the {split_name} split row by row: {refusal}")
    return None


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


def _text_column(dataset: Dataset, text_field: str) -> pa.Array:
    """``text_field`` as one ``large_string`` array: a ``string`` column's chunks cannot join past 2 GiB of text."""
    column = dataset.data.column(text_field)
    if pa.types.is_string(column.type):
        column = column.cast(pa.large_string())
    return column.combine_chunks()


def _string_offsets(array: pa.Array) -> np.ndarray:
    """The int64 byte offsets of a null-free string array's rows into its data buffer."""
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


def _encoder_divergence(
    encoder: Any, tokenizer: Any, texts: pa.Array, offsets: np.ndarray, keep: np.ndarray, threads: int
) -> str | None:
    """Where transformers' own call and ``encoder`` give different ids on the backend probes, every added token in
    context, a spread of kept documents, the longest within the byte budget and all with Unicode category drift.
    Documents outside this set are not compared."""
    sizes = np.diff(offsets)
    candidates = np.flatnonzero(keep & (sizes <= _CHECKED_DOCUMENT_MAX_BYTES))
    picked = candidates[np.linspace(0, len(candidates) - 1, min(_CHECKED_DOCUMENTS, len(candidates)), dtype=np.int64)]
    bounded = np.flatnonzero(keep & (sizes <= _LONGEST_CHECKED_DOCUMENT_BYTES))
    if len(bounded):
        picked = np.append(picked, bounded[np.argmax(sizes[bounded])])
    drift = np.empty(len(texts), dtype=bool)

    def match(start: int, end: int) -> None:
        found = pc.match_substring_regex(texts.slice(start, end - start), _UNICODE_DRIFT)
        drift[start:end] = found.to_numpy(zero_copy_only=False)

    _parallel(match, len(texts), threads)
    picked = np.append(picked, np.flatnonzero(drift & keep))
    added = [token.content for token in tokenizer.added_tokens_decoder.values()]
    probes = [
        *equivalence_probes(tokenizer),
        *(f"x{token}y {token}\n" for token in added),
        *texts.take(pa.array(picked, type=pa.int64())).to_pylist(),
    ]
    expected = tokenizer(probes, add_special_tokens=False, truncation=False)["input_ids"]
    offsets, ids = _encoded_lists(encoder.encode_batch(probes))
    for index, (text, want) in enumerate(zip(probes, expected, strict=True)):
        got = ids[offsets[index] : offsets[index + 1]].tolist()
        if got != want:
            return (
                f"the bulk encoder (gigatoken over {tokenizer.name_or_path}'s tokenizer.json) diverges from the "
                f"tokenizer on {text[:60]!r}: {want[:10]}... != {got[:10]}..."
            )
    return None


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
    fallback's WARNING, when ``encoder`` diverges from the tokenizer on the spot check. gigatoken's encode runs on its
    own thread pool, sized by the CPUs the process may use (``RAYON_NUM_THREADS`` overrides it)."""
    threads = _thread_count(config)
    rows = len(dataset)
    logger.info(f"Tokenizing the {split_name} split ({rows} examples) in bulk with gigatoken...")
    if rows == 0:
        return np.zeros(1, dtype=np.int64), np.zeros(0, dtype=np.int32)
    texts = _text_column(dataset, config.text_field)
    keep = np.ones(rows, dtype=bool)
    if texts.null_count:
        keep = ~texts.is_null().to_numpy(zero_copy_only=False)
        texts = texts.fill_null("")
    text_offsets = _string_offsets(texts)
    keep &= np.diff(text_offsets) > 0
    if keep.any():
        divergence = _encoder_divergence(encoder, tokenizer, texts, text_offsets, keep, threads)
        if divergence is not None:
            _warn_row_by_row(split_name, divergence)
            return None
    offsets, ids = _encoded_lists(encoder.encode_batch(_strings(texts, text_offsets)))
    eos = tokenizer.eos_token_id if config.append_eos else None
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
