"""Check document boundaries after truncation, not only the unclosed tokenizer probes."""

import json

import pytest
from datasets import Dataset
from tokenizers import Tokenizer
from tokenizers.decoders import ByteLevel as ByteLevelDecoder
from tokenizers.models import BPE
from tokenizers.pre_tokenizers import ByteLevel
from transformers import AutoTokenizer

from halo.data.pipeline.text_rows import build_text_row_processor
from halo.data.preprocessed.bulk_text_bake import BULK_BAKE_ENV, LoadingTokenizer, bulk_text_path, bulk_tokenize
from halo.data.preprocessed.metadata import PreprocessingConfig

pytest.importorskip("gigatoken")


@pytest.mark.parametrize(
    ("settings", "sidecar"),
    [
        ({"extra_special_tokens": {"eos_token": "<stop>"}}, None),
        ({"eos_token": "<stop>", "extra_special_tokens": {"eos_token": "<other>"}}, None),
        ({"additional_special_tokens": {"eos_token": "<other>"}, "eos_token": "<stop>"}, None),
        ({"eos_token": "<stop>"}, {"extra_special_tokens": {"eos_token": "<other>"}}),
        ({"eos_token": "<stop>"}, {"eos_token": None}),
        ({"added_tokens_decoder": {}}, {"eos_token": "<stop>"}),
        ({"eos_token": "<stop>", "extra_special_tokens": {"end_message": "<other>"}}, None),
    ],
)
def test_terminal_ids_match_loaded_tokenizer(settings, sidecar, tmp_path, monkeypatch):
    monkeypatch.setenv(BULK_BAKE_ENV, "1")
    backend = Tokenizer(BPE(vocab={s: i for i, s in enumerate(sorted(ByteLevel.alphabet()))}, merges=[]))
    backend.pre_tokenizer = ByteLevel(add_prefix_space=False)
    backend.decoder = ByteLevelDecoder()
    backend.add_special_tokens(["<stop>", "<other>"])
    path = str(tmp_path / "tokenizer.json")
    backend.save(path)
    (tmp_path / "tokenizer_config.json").write_text(json.dumps({"tokenizer_class": "TokenizersBackend", **settings}))
    if sidecar is not None:
        (tmp_path / "special_tokens_map.json").write_text(json.dumps(sidecar))

    def load():
        return AutoTokenizer.from_pretrained(tmp_path, local_files_only=True)

    config = PreprocessingConfig(model_name_or_path=str(tmp_path), mode="text", max_length=8, num_proc=1)
    data = Dataset.from_dict({"text": ["a", "xy<stop>", "12345678", "more than eight"]})
    process = build_text_row_processor(load(), config.max_length)
    loading = LoadingTokenizer(load, path)
    encoder = bulk_text_path(data, loading, config, "train")
    assert encoder is not None
    baked = bulk_tokenize(data, loading, encoder, config, "train")
    assert baked is not None
    assert list(baked) == [process(row) for row in data]
