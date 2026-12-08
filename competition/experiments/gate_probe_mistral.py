# ruff: noqa: PLC0415, T201 -- the container-only modules import inside the Modal function; results print locally.
"""Day-1 gate for the bulk bake on Mistral Small 4's tokenizer, on a Modal CPU container in the stock Halo image.

The tokenizer is loaded the way the reference kit loads it (Halo's ``load_tokenizer`` over the row's pinned snapshot).
The probe checks two things on all 100,000 pinned sample rows. First, that ``bulk_text_refusal`` admits the tokenizer
as-is with ``HALO_BULK_GIGATOKEN_BAKE=1``. Second, that the bulk path's ids (``encode_documents``, with its per-run
check, EOS appended) equal the stock per-row processor's ids, row for row. The tree is the local commit 7346da59:
HALO_TREE=<checkout> modal run gate_probe_mistral.py --out <json>.
"""

import json
import os
import time
from pathlib import Path

import modal

TREE = Path(os.environ.get("HALO_TREE", "/nonexistent"))
REMOTE = "/opt/halo-tree"
REPO, REVISION = "mistralai/Mistral-Small-4-119B-2603", "a11f36bebf709121056b1dbcc943d1c6afbe494d"
image = modal.Image.from_registry("public.ecr.aws/whitecircle/halo:blackwell-1.3.0").entrypoint([])
if modal.is_local():
    for name in ("halo", "scripts", "tests", "pyproject.toml"):
        path = TREE / name
        if path.is_dir():
            image = image.add_local_dir(path, f"{REMOTE}/{name}", ignore=["**/__pycache__/**"])
        else:
            image = image.add_local_file(path, f"{REMOTE}/{name}")
app = modal.App("halo-bulk-bake-gate-mistral")
_STATE: dict = {}


def _stock_chunk(bounds: tuple[int, int]) -> tuple:
    import numpy as np

    lengths, values = [], []
    for text in _STATE["texts"][bounds[0] : bounds[1]]:
        row = _STATE["process"]({"text": text})
        if row["attention_mask"] == [0]:
            lengths.append(-1)
            continue
        lengths.append(len(row["input_ids"]))
        values.extend(row["input_ids"])
    return np.asarray(lengths, dtype=np.int64), np.asarray(values, dtype=np.int64)


@app.function(image=image, cpu=32, memory=65536, timeout=1800, retries=0, max_containers=1, scaledown_window=2)
def gate() -> dict:
    import multiprocessing as mp
    import sys

    sys.path.insert(0, REMOTE)
    os.environ["HALO_BULK_GIGATOKEN_BAKE"] = "1"
    import numpy as np
    import pyarrow.parquet as pq
    from datasets import Dataset
    from datasets.table import InMemoryTable
    from huggingface_hub import snapshot_download

    from halo.data.pipeline.text_rows import build_text_row_processor
    from halo.data.preprocessed import bulk_text_bake
    from halo.data.preprocessed.metadata import PreprocessingConfig
    from halo.data.preprocessed.prepare_dataset_tool import load_tokenizer
    from scripts.benchmarks.reference.launching import TOKENIZER_FILES
    from scripts.benchmarks.reference.preparation import fetch_sample

    sample = Path("/tmp/sample/fineweb.parquet")
    fetch_sample(sample)
    model_dir = snapshot_download(REPO, revision=REVISION, allow_patterns=TOKENIZER_FILES)
    config = PreprocessingConfig(model_name_or_path=model_dir, mode="text", max_length=4096, pack_sequences=True)
    tokenizer = load_tokenizer(config)
    backend = tokenizer.backend_tokenizer
    added = list(tokenizer.added_tokens_decoder.values())
    pre_tokenizer = backend.pre_tokenizer.__getstate__().decode() if backend.pre_tokenizer is not None else ""
    model_state = json.loads(backend.to_str())["model"]
    table = pq.read_table(sample)
    dataset = Dataset(InMemoryTable(table))
    report = {
        "repo": REPO,
        "revision": REVISION,
        "class_mro": [c.__module__ + "." + c.__qualname__ for c in type(tokenizer).__mro__][:4],
        "eos": [tokenizer.eos_token, tokenizer.eos_token_id],
        "split_special_tokens": tokenizer.split_special_tokens,
        "truncation": backend.truncation,
        "padding": backend.padding,
        "added_tokens": len(added),
        "special_added_tokens": sum(token.special for token in added),
        "model_type": model_state.get("type"),
        "ignore_merges": model_state.get("ignore_merges"),
        "byte_fallback": model_state.get("byte_fallback"),
        "pre_tokenizer": pre_tokenizer[:600],
        "refusal": bulk_text_bake.bulk_text_refusal(dataset, tokenizer, config),
    }
    started = time.perf_counter()
    offsets, values = bulk_text_bake.encode_documents(dataset, tokenizer, config, "train")
    report["bulk_s"] = round(time.perf_counter() - started, 2)
    texts = table.column("text").to_pylist()
    _STATE["texts"] = texts
    _STATE["process"] = build_text_row_processor(tokenizer, 4096, truncate=False)
    bounds = [(start, min(start + 1000, len(texts))) for start in range(0, len(texts), 1000)]
    started = time.perf_counter()
    with mp.get_context("fork").Pool(32) as pool:
        parts = pool.map(_stock_chunk, bounds)
    report["stock_s"] = round(time.perf_counter() - started, 1)
    stock_lengths = np.concatenate([part[0] for part in parts])
    stock_values = np.concatenate([part[1] for part in parts])
    kept = stock_lengths[stock_lengths >= 0]
    bulk_lengths = np.diff(offsets)
    report |= {
        "rows": len(texts),
        "rows_stock_kept": int(len(kept)),
        "rows_bulk_kept": int(len(bulk_lengths)),
        "tokens_stock": int(stock_values.size),
        "tokens_bulk": int(values.size),
        "lengths_equal": bool(np.array_equal(kept, bulk_lengths)),
        "values_equal": bool(np.array_equal(stock_values, values.astype(np.int64))),
    }
    if not report["values_equal"] and report["lengths_equal"]:
        starts = np.concatenate([[0], np.cumsum(kept)])
        bad = np.flatnonzero(stock_values != values.astype(np.int64))
        report["rows_value_mismatch"] = int(np.unique(np.searchsorted(starts, bad, side="right") - 1).size)
    print(json.dumps(report, indent=1)[:4000], flush=True)
    return report


@app.local_entrypoint()
def main(out: str) -> None:
    report = gate.remote()
    Path(out).write_text(json.dumps(report, indent=1) + "\n")
    print({k: v for k, v in report.items() if k != "pre_tokenizer"})
