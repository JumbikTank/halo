"""The bulk raw-text bake (:mod:`halo.data.preprocessed.bulk_text_bake`, opted into with ``HALO_BULK_GIGATOKEN_BAKE``)
against the per-row path it stands in for: the same ids, rows and packed rows, its BFD against TRL's own, and every
refusal, the variable unset among them, leaving the per-row path."""

from __future__ import annotations

import json
import logging
import os
from dataclasses import replace
from types import SimpleNamespace
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from datasets import Dataset, load_from_disk
from datasets.table import InMemoryTable
from tokenizers import Tokenizer
from tokenizers.decoders import ByteLevel as ByteLevelDecoder
from tokenizers.models import BPE
from tokenizers.pre_tokenizers import ByteLevel
from transformers import AutoTokenizer, GraniteConfig, PreTrainedTokenizerFast
from trl.data_utils import _pack_bfd

from halo.data.preprocessed import bulk_text_bake, preparation, prepare_dataset_tool, tokenization
from halo.data.preprocessed.bulk_text_bake import (
    BULK_BAKE_ENV,
    bulk_text_refusal,
    pack_bfd_truncate,
)
from halo.data.preprocessed.metadata import PreprocessingConfig
from halo.data.preprocessed.preparation import preprocess_dataset
from halo.data.preprocessed.prepare_dataset_tool import PrepareDatasetArguments, load_input_dataset
from halo.data.preprocessed.tokenization import tokenize_dataset
from halo.data.sources import loading as loading_module
from halo.data.sources import parquet_pages
from halo.data.sources.loading import reload_in_memory_parquet
from tests.common.models import NEMOTRON_3_5_LIGHTNING, QWEN3_0_6B
from tests.common.tiny_models import word_level_tokenizer
from tests.common.tokenizers import load_cached_tokenizer

pytest.importorskip("gigatoken")

_TOKENIZERS = (QWEN3_0_6B, NEMOTRON_3_5_LIGHTNING)
# A local copy of the reference kit's pinned sample (``scripts/benchmarks/reference/preparation.py fetch``).
_SAMPLE_ENV = "HALO_TEST_BULK_BAKE_SAMPLE"
_EDGE_TEXTS = [
    "The quick brown fox jumps over the lazy dog.",
    None,
    "",
    " ",
    "\n\n\t  \r\n",
    "Ünïcodé — em—dashes… “quotes” and emoji 🚀🔥 👩‍👩‍👧‍👦",
    "def f(x):\n\treturn x * 2  # comment\n\n\n   trailing   spaces   ",
    "中文文本，日本語のテキスト、한국어 텍스트.",
    "<|im_end|> a literal special <|endoftext|> mid-text<|im_start|>user",
    "<|im_end|>",
    "1234567890 3.14159 1e-9 0xDEADBEEF",
    "a" * 3000,
    "word " * 5000,  # longer than every max_length below
    "\u200b\u200d\ufeff zero widths \u00a0 nbsp",
]


def _corpus(rows: int, seed: int = 0) -> list[str | None]:
    """Documents of widely spread lengths, a few longer than max_length, with every edge text among them."""
    rng = np.random.default_rng(seed)
    words = ["alpha", "beta", "γάμμα", "дельта", "ε", "zeta's", "η-ta", "θ!", "12", "\n", "  ", "🙂", "über", "naïve"]
    texts: list[str | None] = [
        " ".join(rng.choice(words, size=min(int(rng.lognormal(3.0, 1.4)) + 1, 6000))) for _ in range(rows)
    ]
    step = rows // len(_EDGE_TEXTS)
    for index, text in enumerate(_EDGE_TEXTS):
        texts[index * step + 1] = text
    return texts


@pytest.fixture(autouse=True)
def _bulk_bake(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(BULK_BAKE_ENV, "1")


def _tokenizer(name: str) -> Any:
    """The cached tokenizer, typed as the bake's entry points take it."""
    return load_cached_tokenizer(name)


def _config(name: str, **overrides) -> PreprocessingConfig:
    return PreprocessingConfig(model_name_or_path=name, mode="text", max_length=64, **overrides)


def _per_row(monkeypatch: pytest.MonkeyPatch) -> None:
    """Refuse the bulk path everywhere, so the bake runs its per-row maps."""

    def refuse(*_args, **_kwargs) -> None:
        return None

    monkeypatch.setattr(tokenization, "bulk_text_path", refuse)
    monkeypatch.setattr(preparation, "bulk_text_path", refuse)


def _rows(dataset: Dataset, columns: tuple[str, ...]) -> list[tuple]:
    return list(zip(*(dataset[column] for column in columns), strict=True))


@pytest.mark.parametrize("name", _TOKENIZERS)
@pytest.mark.parametrize(
    ("pack_sequences", "append_eos"), [(True, True), (False, True), (False, False), (True, False)]
)
def test_bulk_tokenize_matches_the_per_row_map(
    name: str, pack_sequences: bool, append_eos: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Ids, attention masks and the kept rows, None/empty/non-text rows dropped and long ones cut (unpacked) or kept
    whole (packed), as the per-row map and its filter leave them."""
    tokenizer = _tokenizer(name)
    config = _config(name, pack_sequences=pack_sequences, append_eos=append_eos)
    dataset = Dataset.from_dict({"text": _corpus(600), "id": [str(i) for i in range(600)]})
    assert bulk_text_refusal(dataset, tokenizer, config) is None
    bulk = tokenize_dataset(dataset, tokenizer, config)
    _per_row(monkeypatch)
    stock = tokenize_dataset(dataset, tokenizer, config)
    assert bulk.column_names == stock.column_names == ["input_ids", "attention_mask"]
    assert bulk.features == stock.features
    assert _rows(bulk, ("input_ids", "attention_mask")) == _rows(stock, ("input_ids", "attention_mask"))
    longest = max(len(ids) for ids in bulk["input_ids"])
    assert (longest > config.max_length) == pack_sequences, longest


@pytest.mark.parametrize("name", _TOKENIZERS)
def test_bulk_packed_bake_matches_tokenize_then_coordinated_pack(
    name: str, monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    """Over several 1000-row pack blocks formed after the filter: the same packed rows, document lengths and stamp,
    a document past max_length cut there and losing its EOS as TRL's truncate does."""
    tokenizer = _tokenizer(name)
    config = _config(name, pack_sequences=True, packing_strategy="bfd", num_proc=2)
    dataset = Dataset.from_dict({"text": _corpus(2_503, seed=1)})
    bulk = preprocess_dataset(dataset, tokenizer, config, output_dir=str(tmp_path / "bulk"))
    _per_row(monkeypatch)
    stock = preprocess_dataset(dataset, tokenizer, config, output_dir=str(tmp_path / "stock"))
    columns = ("input_ids", "seq_lengths")
    assert _rows(bulk["train"], columns) == _rows(stock["train"], columns)
    assert bulk["train"].features == stock["train"].features
    assert replace(bulk["metadata"], created_at="") == replace(stock["metadata"], created_at="")
    eos = tokenizer.eos_token_id
    cut = [ids for ids in bulk["train"]["input_ids"] if len(ids) == config.max_length and eos not in ids]
    assert cut, "the corpus should hold a document cut at max_length"


def _trl_rows(lengths: list[int], seq_length: int) -> list[tuple[list[int], list[int]]]:
    """TRL's own ``_pack_bfd(truncate)`` over one block of documents whose ids name the document and position."""
    documents = [[index * 100_000 + position for position in range(length)] for index, length in enumerate(lengths)]
    table = pa.table({"input_ids": pa.array(documents, type=pa.list_(pa.int64()))})
    packed = _pack_bfd(table, seq_length, on_seq_length_overflow="truncate")
    return list(zip(packed["input_ids"].to_pylist(), packed["seq_lengths"].to_pylist(), strict=True))


def _planned_rows(lengths: list[int], seq_length: int, block_rows: int) -> list[tuple[list[int], list[int]]]:
    documents, cut, row_offsets = pack_bfd_truncate(np.asarray(lengths, dtype=np.int64), seq_length, block_rows)
    rows = []
    for start, end in zip(row_offsets[:-1], row_offsets[1:], strict=True):
        ids = [
            int(doc) * 100_000 + position
            for doc, size in zip(documents[start:end], cut[start:end], strict=True)
            for position in range(size)
        ]
        rows.append((ids, cut[start:end].tolist()))
    return rows


@pytest.mark.parametrize("seed", range(12))
def test_bfd_plan_matches_trl_on_random_blocks(seed: int) -> None:
    """Random blocks heavy in ties, empty documents and documents past seq_length."""
    rng = np.random.default_rng(seed)
    seq_length = int(rng.choice([1, 2, 7, 16, 64, 100]))
    rows = int(rng.integers(1, 400))
    spread = int(rng.choice([2, seq_length + 3, 3 * seq_length]))
    lengths = rng.integers(0, spread + 1, size=rows).tolist()
    assert _planned_rows(lengths, seq_length, block_rows=rows) == _trl_rows(lengths, seq_length)


def test_bfd_plan_matches_trl_on_corpus_scale_blocks() -> None:
    """Blocks of 1000 documents with a pre-training corpus's length spread at max_length 4096, packed block by block
    as ``coordinated_pack`` packs them."""
    rng = np.random.default_rng(7)
    seq_length, block_rows = 4096, 1000
    lengths = np.minimum(rng.lognormal(6.6, 1.1, size=2_600).astype(np.int64) + 1, 60_000).tolist()
    expected = []
    for start in range(0, len(lengths), block_rows):
        block = lengths[start : start + block_rows]
        expected += [
            ([value + start * 100_000 for value in ids], sizes) for ids, sizes in _trl_rows(block, seq_length)
        ]
    assert _planned_rows(lengths, seq_length, block_rows) == expected


def _refused_by_config(knob: str, value) -> PreprocessingConfig:
    return _config(QWEN3_0_6B, pack_sequences=True, **{knob: value})


@pytest.mark.parametrize(
    "refusal",
    [
        "unset",
        "eos_token",
        "split_special_tokens",
        "word_level",
        "no_gigatoken",
        "selected_rows",
        "binary_text",
        "multi_rank",
        "bfd_split",
    ],
)
def test_a_refused_split_takes_the_per_row_path(
    refusal: str, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Each refusal names itself and leaves the per-row map, which never reaches the bulk encoder; with the variable
    set, the fallback is a WARNING naming the variable, the split and the refusal."""
    tokenizer = _tokenizer(QWEN3_0_6B)
    config = _config(QWEN3_0_6B, pack_sequences=True)
    dataset = Dataset.from_dict({"text": ["one document", "", "two documents"]})
    if refusal == "unset":
        monkeypatch.setenv(BULK_BAKE_ENV, "0")
    elif refusal == "eos_token":
        config = _refused_by_config("eos_token", "<|endoftext|>")
    elif refusal == "split_special_tokens":
        tokenizer.split_special_tokens = True
    elif refusal == "word_level":
        tokenizer = word_level_tokenizer(["one", "two", "document", "documents"])
    elif refusal == "no_gigatoken":
        monkeypatch.setattr(bulk_text_bake, "gigatoken", None)
    elif refusal == "selected_rows":
        dataset = dataset.select([2, 0, 1])
    elif refusal == "binary_text":
        dataset = Dataset.from_dict({"text": [b"one document", b"two"]})
    elif refusal == "multi_rank":
        monkeypatch.setattr(bulk_text_bake, "is_multi_rank_run", lambda: True)
    elif refusal == "bfd_split":
        config = _config(QWEN3_0_6B, pack_sequences=True, packing_strategy="bfd_split")
    reason = bulk_text_refusal(dataset, tokenizer, config)
    assert reason is not None

    def never(*_args, **_kwargs):
        pytest.fail("a refused split reached the bulk path")

    monkeypatch.setattr(tokenization, "bulk_tokenize", never)
    caplog.set_level(logging.DEBUG, logger=bulk_text_bake.__name__)
    if refusal == "binary_text":
        with pytest.raises(ValueError, match="Every example"):
            tokenize_dataset(dataset, tokenizer, config)
        return
    rows = tokenize_dataset(dataset, tokenizer, config)["input_ids"]
    fallback = [record for record in caplog.records if record.name == bulk_text_bake.__name__]
    assert len(fallback) == 1 and reason in fallback[0].getMessage(), fallback
    if refusal == "unset":
        assert fallback[0].levelno == logging.DEBUG
    else:
        assert fallback[0].levelno == logging.WARNING
        assert f"{BULK_BAKE_ENV}=1, but the train split is tokenized row by row" in fallback[0].getMessage()
    texts = [text for text in dataset["text"] if text]
    expected = [ids + [tokenizer.eos_token_id] for ids in tokenizer(texts, add_special_tokens=False)["input_ids"]]
    assert rows == expected


def test_a_split_losing_every_row_raises_as_the_filter_does() -> None:
    tokenizer = _tokenizer(QWEN3_0_6B)
    dataset = Dataset.from_dict({"text": [None, "", None]})
    with pytest.raises(
        ValueError, match=r"Every example in the 'train' split was dropped during tokenization \(3 → 0\)"
    ):
        tokenize_dataset(dataset, tokenizer, _config(QWEN3_0_6B, pack_sequences=True))


def _fallback_warnings(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [
        record.getMessage()
        for record in caplog.records
        if record.name == bulk_text_bake.__name__ and record.levelno == logging.WARNING
    ]


def test_an_encoder_diverging_from_the_tokenizer_takes_the_per_row_path(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, tmp_path
) -> None:
    """A bulk encoder that disagrees with transformers' own call on the probes or the checked documents never writes
    its ids: the split is baked row by row, unpacked or packed, with the fallback WARNING naming the divergence."""
    tokenizer = _tokenizer(QWEN3_0_6B)
    real = bulk_text_bake.build_bulk_encoder

    class OffByOne:
        def __init__(self, encoder) -> None:
            self.encoder = encoder

        def encode_batch(self, texts):
            return self.encoder.encode_batch(texts) + 1

    dataset = Dataset.from_dict({"text": ["some text", "more text"]})
    config = _config(QWEN3_0_6B, pack_sequences=True)
    caplog.set_level(logging.WARNING, logger=bulk_text_bake.__name__)
    monkeypatch.setattr(bulk_text_bake, "build_bulk_encoder", lambda tok: OffByOne(real(tok)))
    rows = tokenize_dataset(dataset, tokenizer, _config(QWEN3_0_6B))
    packed = preprocess_dataset(dataset, tokenizer, config, output_dir=str(tmp_path / "bulk"))
    fallback = _fallback_warnings(caplog)
    assert len(fallback) == 2 and all("row by row: the bulk encoder" in message for message in fallback), fallback
    assert all("diverges from the tokenizer" in message for message in fallback), fallback
    _per_row(monkeypatch)
    assert rows.to_dict() == tokenize_dataset(dataset, tokenizer, _config(QWEN3_0_6B)).to_dict()
    stock = preprocess_dataset(dataset, tokenizer, config, output_dir=str(tmp_path / "stock"))
    assert packed["train"].to_dict() == stock["train"].to_dict()


def test_a_document_with_a_letter_newer_than_re2s_tables_is_spot_checked(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """A document holding a letter of a Unicode version RE2's tables predate (U+10940, Unicode 17), which gigatoken and
    tokenizers may split apart, is always among the spot check's documents: an encoder diverging only on it sends the
    split row by row."""
    tokenizer = _tokenizer(QWEN3_0_6B)
    real = bulk_text_bake.build_bulk_encoder

    class OffOnNewLetters:
        def __init__(self, encoder) -> None:
            self.encoder = encoder

        def encode_batch(self, texts):
            encoded = self.encoder.encode_batch(texts)
            return encoded + 1 if isinstance(texts, list) and any("\U00010940" in text for text in texts) else encoded

    texts = _corpus(600)
    texts[3] = "a word in a newer script: \U00010940\U00010941"
    dataset = Dataset.from_dict({"text": texts})
    caplog.set_level(logging.WARNING, logger=bulk_text_bake.__name__)
    monkeypatch.setattr(bulk_text_bake, "build_bulk_encoder", lambda tok: OffOnNewLetters(real(tok)))
    rows = tokenize_dataset(dataset, tokenizer, _config(QWEN3_0_6B))
    fallback = _fallback_warnings(caplog)
    assert len(fallback) == 1 and "diverges from the tokenizer" in fallback[0], fallback
    _per_row(monkeypatch)
    assert rows.to_dict() == tokenize_dataset(dataset, tokenizer, _config(QWEN3_0_6B)).to_dict()


def _byte_level_bpe_missing_a_byte() -> PreTrainedTokenizerFast:
    """A byte-level BPE whose vocab lacks the NUL byte's symbol, as BLOOM's, Falcon's and StarCoder2's lack bytes:
    Halo's gate admits it and transformers encodes text without NUL, but gigatoken 0.9.0 cannot load it."""
    symbols = sorted(set(ByteLevel.alphabet()) - {"Ā"})  # "Ā" stands for byte 0x00 in the byte-level alphabet
    backend = Tokenizer(BPE(vocab={symbol: index for index, symbol in enumerate(symbols)}, merges=[]))
    backend.pre_tokenizer = ByteLevel(add_prefix_space=False)
    backend.decoder = ByteLevelDecoder()
    return PreTrainedTokenizerFast(tokenizer_object=backend, eos_token="<|endoftext|>")


@pytest.mark.parametrize("pack_sequences", [False, True])
def test_a_tokenizer_gigatoken_cannot_load_takes_the_per_row_path(
    pack_sequences: bool, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, tmp_path
) -> None:
    """An admitted tokenizer gigatoken refuses to load bakes row by row, tokenized and baked, with the fallback
    WARNING naming gigatoken's refusal, instead of failing a bake the per-row path runs."""
    tokenizer = _byte_level_bpe_missing_a_byte()
    config = _config("byte-level-bpe-missing-a-byte", pack_sequences=pack_sequences)
    dataset = Dataset.from_dict({"text": _corpus(300)})
    assert bulk_text_refusal(dataset, tokenizer, config) is None
    caplog.set_level(logging.WARNING, logger=bulk_text_bake.__name__)
    rows = tokenize_dataset(dataset, tokenizer, config)
    baked = preprocess_dataset(dataset, tokenizer, config, output_dir=str(tmp_path / "bulk"))
    fallback = _fallback_warnings(caplog)
    refusal = "the train split is tokenized row by row: gigatoken cannot load the tokenizer (Byte remapping failed"
    assert len(fallback) == 2 and all(refusal in message for message in fallback), fallback
    _per_row(monkeypatch)
    assert rows.to_dict() == tokenize_dataset(dataset, tokenizer, config).to_dict()
    stock = preprocess_dataset(dataset, tokenizer, config, output_dir=str(tmp_path / "stock"))
    assert baked["train"].to_dict() == stock["train"].to_dict()
    assert replace(baked["metadata"], created_at="") == replace(stock["metadata"], created_at="")


def _tokenizer_directory(tokenizer: Any, directory, **config) -> Any:
    """``tokenizer``'s tokenizer.json in ``directory`` with a tokenizer_config.json naming TokenizersBackend, its EOS
    and ``config``: what transformers loads as the file alone, unless ``config`` says otherwise."""
    directory.mkdir(parents=True, exist_ok=True)
    tokenizer.backend_tokenizer.save(str(directory / "tokenizer.json"))
    tokenizer_config = {"tokenizer_class": "TokenizersBackend", "eos_token": tokenizer.eos_token, **config}
    (directory / "tokenizer_config.json").write_text(json.dumps(tokenizer_config))
    return directory


def _loading(directory) -> bulk_text_bake.LoadingTokenizer:
    load = lambda: AutoTokenizer.from_pretrained(directory)  # noqa: E731
    return bulk_text_bake.LoadingTokenizer(load, str(directory / "tokenizer.json"))


@pytest.mark.parametrize("name", _TOKENIZERS)
def test_a_loading_tokenizer_bakes_with_its_file_encoder(
    name: str, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, tmp_path
) -> None:
    """For files transformers loads as tokenizer.json alone, the encoder gigatoken builds from the file stands on the
    child's check, transformers never loads the tokenizer in the bake, and the rows are the per-row map's under the
    tokenizer transformers loads from the directory."""
    directory = _tokenizer_directory(_tokenizer(name), tmp_path / "tokenizer")
    config = _config(name)
    dataset = Dataset.from_dict({"text": _corpus(600)})
    loading = _loading(directory)
    monkeypatch.setattr(bulk_text_bake, "build_bulk_encoder", lambda _: pytest.fail("the file encoder did not stand"))
    caplog.set_level(logging.WARNING, logger=bulk_text_bake.__name__)
    bulk = tokenize_dataset(dataset, loading, config)
    assert not _fallback_warnings(caplog) and loading._tokenizer is None
    _per_row(monkeypatch)
    columns = ("input_ids", "attention_mask")
    expected = tokenize_dataset(dataset, AutoTokenizer.from_pretrained(directory), config)
    assert _rows(bulk, columns) == _rows(expected, columns)


# Files under which transformers may load a tokenizer otherwise than its tokenizer.json alone: (tokenizer_config.json
# keys, another file's name and text).
_FILE_FALLBACKS = {
    "a special token tokenizer.json lacks": ({"extra_special_tokens": ["<|zqxj|>"]}, None),
    "split_special_tokens": ({"split_special_tokens": True}, None),
    "a tokenizer_config key outside the inert ones": ({"add_prefix_space": True}, None),
    "another tokenizer class": ({"tokenizer_class": "Qwen2Tokenizer"}, None),
    "the Mistral regex fix": ({"fix_mistral_regex": True}, None),
    "a model type with its own tokenizer class": ({}, ("config.json", '{"model_type": "qwen2"}')),
    "an added_tokens.json": ({}, ("added_tokens.json", "{}")),
    "EOS named otherwise in special_tokens_map.json": ({}, ("special_tokens_map.json", '{"eos_token": "<|zqxj|>"}')),
    "added_tokens_decoder flags unlike tokenizer.json's": ({"added_tokens_decoder": "eos lstrip"}, None),
}


@pytest.mark.parametrize("fallback", list(_FILE_FALLBACKS))
def test_files_transformers_may_load_otherwise_take_the_transformers_load(fallback: str, tmp_path) -> None:
    """Each file layout under which transformers may encode otherwise than tokenizer.json alone sends the bake to
    transformers' own load, inside the bake: the rows are the ones the bake gives that tokenizer itself."""
    tokenizer = _tokenizer(QWEN3_0_6B)
    config_keys, other_file = _FILE_FALLBACKS[fallback]
    if config_keys.get("added_tokens_decoder"):
        flags = {**tokenizer.backend_tokenizer.get_added_tokens_decoder()[tokenizer.eos_token_id].__getstate__()}
        config_keys = {"added_tokens_decoder": {str(tokenizer.eos_token_id): {**flags, "lstrip": True}}}
    directory = _tokenizer_directory(tokenizer, tmp_path / "tokenizer", **config_keys)
    if other_file:
        (directory / other_file[0]).write_text(other_file[1])
    config = _config(QWEN3_0_6B)
    dataset = Dataset.from_dict({"text": ["one <|zqxj|> two", "<|im_end|> three", " four<|endoftext|>"]})
    loading = _loading(directory)
    rows = tokenize_dataset(dataset, loading, config)
    assert loading._tokenizer is not None
    assert rows.to_dict() == tokenize_dataset(dataset, AutoTokenizer.from_pretrained(directory), config).to_dict()


def test_a_file_check_that_never_reports_takes_the_transformers_load(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    """A child check that never reports is killed past the timeout, and the tokenizer is loaded through
    transformers: the rows are the per-row map's."""
    directory = _tokenizer_directory(_tokenizer(QWEN3_0_6B), tmp_path / "tokenizer")
    (tmp_path / "hang.py").write_text("import time\ntime.sleep(3600)\n")
    monkeypatch.setattr(bulk_text_bake, "tokenizer_file_check", SimpleNamespace(__file__=str(tmp_path / "hang.py")))
    monkeypatch.setattr(bulk_text_bake, "_REPORT_TIMEOUT_SECONDS", 1)
    config = _config(QWEN3_0_6B)
    dataset = Dataset.from_dict({"text": _corpus(50)})
    loading = _loading(directory)
    rows = tokenize_dataset(dataset, loading, config)
    assert loading._process.poll() is not None and loading._tokenizer is not None
    _per_row(monkeypatch)
    assert rows.to_dict() == tokenize_dataset(dataset, AutoTokenizer.from_pretrained(directory), config).to_dict()


def test_the_input_read_builds_a_loading_tokenizers_encoder(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    """The in-memory input read builds the encoder of the LoadingTokenizer ``load_tokenizer`` returned while its
    windows decode, and the bake takes that encoder."""
    monkeypatch.setattr(parquet_pages, "_WINDOWED_CHUNK_BYTES", 1)
    directory = _tokenizer_directory(_tokenizer(QWEN3_0_6B), tmp_path / "tokenizer")
    path = tmp_path / "sample.parquet"
    pq.write_table(pa.table({"text": _corpus(2000)}), path, data_page_size=8_000, write_batch_size=100)
    config = PreprocessingConfig(model_name_or_path=str(directory), mode="text", max_length=64)
    loading = prepare_dataset_tool.load_tokenizer(config)
    dataset = load_input_dataset(PrepareDatasetArguments(input=str(path), output=str(tmp_path / "out")))["train"]
    assert loading._encoder
    built = loading._encoder
    rows = tokenize_dataset(dataset, loading, config)
    assert loading.file_encoder() is built and loading._tokenizer is None
    expected = tokenize_dataset(dataset, AutoTokenizer.from_pretrained(directory), config)
    assert rows.to_dict() == expected.to_dict()


def test_prepare_datasets_bake_builds_the_bulk_encoder_while_it_decodes(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    """``prepare_dataset.py``'s own bake (``run_dataset_preparation``) builds its tokenizer's bulk encoder during the
    input read, as the reference kit's call order does, and bakes with that one build."""
    monkeypatch.setattr(parquet_pages, "_WINDOWED_CHUNK_BYTES", 1)
    tokenizer = _tokenizer(QWEN3_0_6B)
    directory = _tokenizer_directory(tokenizer, tmp_path / "tokenizer")
    GraniteConfig(
        vocab_size=len(tokenizer), hidden_size=8, intermediate_size=8, num_hidden_layers=1, num_attention_heads=1
    ).save_pretrained(directory)
    path = tmp_path / "sample.parquet"
    pq.write_table(pa.table({"text": _corpus(2000)}), path, data_page_size=8_000, write_batch_size=100)
    reading, builds = [False], []
    real_read, real_build = loading_module.read_table_parallel, bulk_text_bake.build_bulk_encoder

    def read(*args):
        reading[0] = True
        try:
            return real_read(*args)
        finally:
            reading[0] = False

    def build(tok):
        builds.append(reading[0])
        return real_build(tok)

    monkeypatch.setattr(loading_module, "read_table_parallel", read)
    monkeypatch.setattr(bulk_text_bake, "build_bulk_encoder", build)
    args = PrepareDatasetArguments(input=str(path), output=str(tmp_path / "out"))
    config = PreprocessingConfig(model_name_or_path=str(directory), mode="text", max_length=64, pack_sequences=True)
    prepare_dataset_tool.run_dataset_preparation(args, config)
    assert builds == [True]
    assert load_from_disk(str(tmp_path / "out"))["train"].num_rows > 0


def test_load_tokenizer_starts_loading_a_bulk_bakes_tokenizer(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    """For a bake the bulk path may take, ``load_tokenizer`` returns a :class:`LoadingTokenizer`, whose attributes
    are the tokenizer's (the reference kit reads ``backend_tokenizer``); without the variable, the tokenizer."""
    tokenizer = _tokenizer(QWEN3_0_6B)
    tokenizer.save_pretrained(tmp_path)
    config = PreprocessingConfig(model_name_or_path=str(tmp_path), mode="text")
    loading = prepare_dataset_tool.load_tokenizer(config)
    assert isinstance(loading, bulk_text_bake.LoadingTokenizer)
    assert loading.backend_tokenizer.to_str() == tokenizer.backend_tokenizer.to_str()
    monkeypatch.delenv(BULK_BAKE_ENV)
    assert not isinstance(prepare_dataset_tool.load_tokenizer(config), bulk_text_bake.LoadingTokenizer)


def test_a_local_parquet_loads_in_memory_and_back_for_the_per_row_path(tmp_path, monkeypatch) -> None:
    """The in-memory read writes no ``datasets`` cache and holds the rows the cached load holds; the per-row path
    loads the file again through ``datasets``, as it always did."""
    path = tmp_path / "sample.parquet"
    pq.write_table(pa.table({"id": ["a", "b", "c"], "text": ["one", None, "three"]}), path)
    args = PrepareDatasetArguments(input=str(path), output=str(tmp_path / "out"))
    loaded = load_input_dataset(args)["train"]
    assert loaded.cache_files == []
    monkeypatch.delenv(BULK_BAKE_ENV)
    stock = load_input_dataset(args)["train"]
    reloaded = reload_in_memory_parquet(loaded)
    assert reloaded.cache_files
    for split in (loaded, reloaded):
        assert split.features == stock.features
        assert split.to_list() == stock.to_list()
    assert reload_in_memory_parquet(stock) is stock


def test_a_parquet_past_the_text_bound_loads_through_datasets(tmp_path, monkeypatch) -> None:
    """The in-memory read is bounded by the file's decoded size against the bulk path's text bound."""
    monkeypatch.setattr(prepare_dataset_tool, "BULK_MAX_TEXT_BYTES", 16)
    path = tmp_path / "sample.parquet"
    pq.write_table(pa.table({"text": ["a document longer than sixteen bytes"]}), path)
    loaded = load_input_dataset(PrepareDatasetArguments(input=str(path), output=str(tmp_path / "out")))["train"]
    assert loaded.cache_files


def test_a_string_column_is_joined_as_large_string() -> None:
    """Chunks of a ``string`` column join as one ``large_string`` buffer, whose offsets hold past 2 GiB of text,
    sliced chunks and an empty one included; a null row joins as its (empty) bytes."""
    chunks = [pa.array(["ab", None, "cde"]), pa.array([], pa.string()), pa.array(["x", "", "yz", "w"]).slice(1, 3)]
    dataset = Dataset(InMemoryTable(pa.table({"text": pa.chunked_array(chunks)})))
    for threads in (1, 2):
        joined, offsets = bulk_text_bake._text_column(dataset, "text", threads)
        assert joined.type == pa.large_string()
        assert joined.to_pylist() == ["ab", "", "cde", "", "yz", "w"]
        assert offsets.tolist() == [0, 2, 2, 5, 5, 7, 8]
    one = Dataset(InMemoryTable(pa.table({"text": pa.array(["x", "", "yz", "w"]).slice(1, 3)})))
    assert bulk_text_bake._text_column(one, "text", 2)[0].to_pylist() == ["", "yz", "w"]


def test_without_the_variable_a_local_parquet_loads_through_datasets(tmp_path, monkeypatch) -> None:
    monkeypatch.delenv(BULK_BAKE_ENV)
    path = tmp_path / "sample.parquet"
    pq.write_table(pa.table({"text": ["one", "two"]}), path)
    loaded = load_input_dataset(PrepareDatasetArguments(input=str(path), output=str(tmp_path / "out")))["train"]
    assert loaded.cache_files


# How pyarrow writes the file; past ``dictionary_pagesize_limit`` its pages fall back from dictionary to plain.
_PAGE_LAYOUTS = {
    "dictionary falling back to plain pages": {},
    "plain pages only": {"use_dictionary": False},
    "every page dictionary-encoded": {"dictionary_pagesize_limit": 1 << 20},
    "data page v2": {"data_page_version": "2.0"},
    "zstd and a page index": {"compression": "zstd", "write_page_index": True},
    "several row groups": {"row_group_size": 700, "use_dictionary": False},
}


@pytest.mark.parametrize("under_a_call", [False, True])
@pytest.mark.parametrize("layout", list(_PAGE_LAYOUTS))
def test_a_parquet_string_column_decodes_in_page_windows_as_read_table(
    layout: str, under_a_call: bool, tmp_path, monkeypatch
) -> None:
    """A string column decoded in windows of whole pages on threads gives ``pq.read_table``'s rows, schema and
    metadata, nulls and the other columns included, for each page layout pyarrow writes; also with a call run once
    while the windows decode."""
    monkeypatch.setattr(parquet_pages, "_WINDOWED_CHUNK_BYTES", 1)
    texts = _corpus(3000, seed=1)
    if layout == "every page dictionary-encoded":
        texts = [texts[index % 40] for index in range(3000)]
    path = tmp_path / "sample.parquet"
    table = pa.table({"id": [str(index) for index in range(3000)], "text": texts, "n": list(range(3000))})
    layout_options = {"dictionary_pagesize_limit": 20_000, **_PAGE_LAYOUTS[layout]}
    pq.write_table(table, path, data_page_size=8_000, write_batch_size=100, **layout_options)
    calls: list[int] = []
    read = parquet_pages.read_table_parallel(str(path), 4, (lambda: calls.append(1)) if under_a_call else None)
    assert read.equals(pq.read_table(path)) and read.schema.equals(pq.read_table(path).schema, check_metadata=True)
    assert len(calls) == under_a_call
    assert (
        read.column("text").num_chunks > pq.ParquetFile(path).metadata.num_row_groups or "dictionary-encoded" in layout
    )


@pytest.mark.parametrize(
    "table",
    [
        pa.table({"text": pa.array(["a", None, "bc"] * 50, pa.large_string())}),
        pa.table({"text": ["a", None, "bc"] * 50, "nested": [[1, 2]] * 150}),
    ],
    ids=["large_string", "nested column"],
)
def test_a_parquet_layout_not_windowed_reads_through_read_table(table: pa.Table, tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(parquet_pages, "_WINDOWED_CHUNK_BYTES", 1)
    path = tmp_path / "sample.parquet"
    pq.write_table(table, path)
    assert parquet_pages.read_table_parallel(str(path), 4).equals(pq.read_table(path))


@pytest.mark.skipif(not os.environ.get(_SAMPLE_ENV), reason=f"{_SAMPLE_ENV} names no pinned sample parquet")
@pytest.mark.parametrize("name", _TOKENIZERS)
def test_bulk_bake_matches_the_per_row_bake_on_real_rows(name: str, monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    """The first rows of the reference kit's pinned FineWeb-Edu sample (``preparation.py fetch``), at the kit's
    max_length: the same tokenized rows and the same packed bake."""
    tokenizer = _tokenizer(name)
    table = pq.read_table(os.environ[_SAMPLE_ENV]).slice(0, 3_000)
    dataset = Dataset(InMemoryTable(table))
    config = PreprocessingConfig(
        model_name_or_path=name, mode="text", max_length=4096, pack_sequences=True, num_proc=4
    )
    bulk_rows = tokenize_dataset(dataset, tokenizer, config)["input_ids"]
    bulk_packed = preprocess_dataset(dataset, tokenizer, config)["train"]
    _per_row(monkeypatch)
    assert bulk_rows == tokenize_dataset(dataset, tokenizer, config)["input_ids"]
    stock_packed = preprocess_dataset(dataset, tokenizer, config)["train"]
    columns = ("input_ids", "seq_lengths")
    assert _rows(bulk_packed, columns) == _rows(stock_packed, columns)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
