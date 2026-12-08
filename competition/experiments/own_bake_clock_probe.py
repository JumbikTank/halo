"""One kit launch (scripts/benchmarks/reference/preparation.py's own main, unmodified) with timers around the bulk
bake's steps, for the head's clock breakdown. Run with the tree as cwd and the kit's launch env; prints CLOCK_PROBE."""

import functools
import json
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path.cwd()))

import scripts.benchmarks.reference.preparation as kit  # noqa: E402
from halo.data.preprocessed import bulk_text_bake, preparation, prepare_dataset_tool  # noqa: E402

SPANS: dict[str, list[float]] = {}
LOCK = threading.Lock()


def timed(owner, name: str, label: str | None = None) -> None:
    original = getattr(owner, name)

    @functools.wraps(original)
    def wrapper(*args, **kwargs):
        began = time.perf_counter()
        try:
            return original(*args, **kwargs)
        finally:
            with LOCK:
                SPANS.setdefault(label or name, []).append(round(time.perf_counter() - began, 4))

    setattr(owner, name, wrapper)


class TimedEncoder:
    def __init__(self, encoder) -> None:
        self.encoder = encoder

    def __getattr__(self, name):
        return getattr(self.encoder, name)

    def encode_batch(self, texts):
        began = time.perf_counter()
        try:
            return self.encoder.encode_batch(texts)
        finally:
            key = "encode_batch(bulk)" if len(texts) > 1000 else "encode_batch(check)"
            SPANS.setdefault(key, []).append(round(time.perf_counter() - began, 4))


build = bulk_text_bake.build_bulk_encoder


def timed_build(tokenizer):
    began = time.perf_counter()
    encoder = build(tokenizer)
    SPANS.setdefault("build_bulk_encoder", []).append(round(time.perf_counter() - began, 4))
    return TimedEncoder(encoder)


bulk_text_bake.build_bulk_encoder = timed_build
for owner, name in [
    (kit, "load_tokenizer"),
    (kit, "load_input_dataset"),
    (kit, "tokenize_dataset"),
    (kit, "run_dataset_preparation"),
    (kit, "read_artifact"),
    (prepare_dataset_tool, "load_tokenizer"),
    (prepare_dataset_tool, "read_parquet_in_memory"),
    (prepare_dataset_tool, "bake"),
    (prepare_dataset_tool, "reject_unpackable_family"),
    (prepare_dataset_tool, "publish_local_output"),
    (bulk_text_bake, "_check_encoder"),
    (bulk_text_bake, "_encoded_lists"),
    (bulk_text_bake, "_close_documents"),
    (bulk_text_bake, "pack_bfd_truncate"),
    (bulk_text_bake, "_parallel"),
    (bulk_text_bake, "_list_column"),
    (bulk_text_bake, "encode_documents"),
    (bulk_text_bake, "bulk_bake_packed"),
    (bulk_text_bake, "bulk_tokenize"),
    (preparation, "_write_artifact"),
]:
    timed(owner, name)
timed(prepare_dataset_tool.AutoConfig, "from_pretrained", "AutoConfig.from_pretrained")

try:
    kit.main(sys.argv[1:])
finally:
    print("CLOCK_PROBE " + json.dumps(SPANS), flush=True)  # noqa: T201
