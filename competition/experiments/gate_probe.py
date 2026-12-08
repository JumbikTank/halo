# ruff: noqa: PLC0415, T201 -- the container-only modules import inside the Modal function; results print locally.
"""Day-1 gates for the own bulk bake: G1 gigatoken 0.9.0 bulk ids == stock ids on all 100k pinned rows (Inkling,
Nemotron); G2 engine build + 16-thread encode time on 16 pinned CPUs. Runs in the stock image on Modal CPU.

HALO_TREE=/tmp/halo-own-bake modal run gate_probe.py --out /tmp/own-bake-work/gates.json
"""

import json
import os
import time
from pathlib import Path

import modal

TREE = Path(os.environ.get("HALO_TREE", "/nonexistent"))
REMOTE = "/opt/halo-tree"
image = modal.Image.from_registry("public.ecr.aws/whitecircle/halo:blackwell-1.3.0").entrypoint([])
if modal.is_local():
    for name in ("halo", "scripts", "tests", "pyproject.toml"):
        path = TREE / name
        if path.is_dir():
            image = image.add_local_dir(path, f"{REMOTE}/{name}", ignore=["**/__pycache__/**"])
        else:
            image = image.add_local_file(path, f"{REMOTE}/{name}")
app = modal.App("halo-own-bake-gates")

MODELS = {
    "inkling": ("thinkingmachines/Inkling-2-Small", "885d78bfca61a7e9a498e33cfa7ad35850533b8c"),
    "nemotron": ("nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16", "a9904d24bcc1d289a1950fa9d2b978c47cf903b9"),
}


def _stock_chunk(args):
    start, end = args
    texts = _STATE["texts"][start:end]
    process = _STATE["process"]
    lengths, values = [], []
    import numpy as np

    for text in texts:
        row = process({"text": text})
        if row["attention_mask"] == [0]:
            lengths.append(-1)
            continue
        lengths.append(len(row["input_ids"]))
        values.extend(row["input_ids"])
    return np.asarray(lengths, dtype=np.int64), np.asarray(values, dtype=np.int64)


_STATE: dict = {}


@app.function(image=image, cpu=32, memory=65536, timeout=1800, retries=0, max_containers=1, scaledown_window=2)
def gates() -> dict:
    import multiprocessing as mp
    import resource
    import sys

    sys.path.insert(0, REMOTE)
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    import numpy as np
    import pyarrow.parquet as pq
    from huggingface_hub import snapshot_download
    from transformers import AutoTokenizer

    from halo.data.pipeline.text_rows import build_text_row_processor
    from scripts.benchmarks.reference.launching import TOKENIZER_FILES
    from scripts.benchmarks.reference.preparation import fetch_sample

    all_cpus = sorted(os.sched_getaffinity(0))
    sample = Path("/tmp/sample/fineweb.parquet")
    t0 = time.perf_counter()
    fetch_sample(sample)
    report: dict = {"fetch_s": round(time.perf_counter() - t0, 1), "cpus": len(all_cpus)}
    import gigatoken
    import gigatoken.gigatoken_rs as grs

    report["gigatoken"] = getattr(gigatoken, "__version__", None)
    from importlib.metadata import version

    report["gigatoken_dist"] = version("gigatoken")
    for key, (repo, revision) in MODELS.items():
        model_dir = snapshot_download(repo, revision=revision, allow_patterns=TOKENIZER_FILES)
        tokenizer = AutoTokenizer.from_pretrained(model_dir)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        backend = tokenizer.backend_tokenizer
        info = {
            "class_mro": [c.__module__ + "." + c.__qualname__ for c in type(tokenizer).__mro__][:6],
            "eos": [tokenizer.eos_token, tokenizer.eos_token_id],
            "split_special_tokens": tokenizer.split_special_tokens,
            "truncation": backend.truncation,
            "padding": backend.padding,
            "encode_special_tokens": backend.encode_special_tokens,
            "len": len(tokenizer),
        }
        # --- G2 timings, pinned to 16 CPUs (main thread; rayon pool is created on first parallel use) ---
        os.sched_setaffinity(0, all_cpus[:16])
        timings = {}
        for rep in range(2):
            ru0 = resource.getrusage(resource.RUSAGE_SELF)
            c0 = ru0.ru_utime + ru0.ru_stime
            t = time.perf_counter()
            table = pq.read_table(sample, columns=["text"])
            t_read = time.perf_counter()
            data = backend.to_str()
            t_json = time.perf_counter()
            engine = grs.load_hf_json(data)
            t_build = time.perf_counter()
            column = table.column("text").combine_chunks()
            import pyarrow.compute as pc

            pc_valid = pc.and_(pc.is_valid(column), pc.greater(pc.binary_length(column), 0))
            keep = column.filter(pc_valid) if pc_valid.false_count else column
            texts = keep.to_pylist()
            t_list = time.perf_counter()
            encoded = engine.encode_batch(texts, parallel=True)
            t_enc = time.perf_counter()
            import awkward as ak

            layout = ak.to_layout(encoded)
            offsets = np.asarray(layout.offsets.data)
            values = np.asarray(layout.content.data)
            n = len(offsets) - 1
            eos = tokenizer.eos_token_id
            out = np.empty(len(values) + n, dtype=np.int64)
            eos_at = offsets[1:] + np.arange(1, n + 1)
            eos_at -= 1
            mask = np.ones(len(out), dtype=bool)
            mask[eos_at] = False
            out[mask] = values
            out[eos_at] = eos
            t_eos = time.perf_counter()
            ru1 = resource.getrusage(resource.RUSAGE_SELF)
            timings[f"rep{rep}"] = {
                "read_s": round(t_read - t, 3),
                "to_str_s": round(t_json - t_read, 3),
                "build_s": round(t_build - t_json, 3),
                "to_list_s": round(t_list - t_build, 3),
                "encode_s": round(t_enc - t_list, 3),
                "eos_s": round(t_eos - t_enc, 3),
                "total_s": round(t_eos - t, 3),
                "cpu_s": round(ru1.ru_utime + ru1.ru_stime - c0, 2),
                "json_mb": round(len(data) / 1e6, 1),
                "offsets_dtype": str(offsets.dtype),
                "values_dtype": str(values.dtype),
            }
            # awkward zero-copy input variant
            t = time.perf_counter()
            ak_in = ak.from_arrow(keep, highlevel=True)
            t_ak = time.perf_counter()
            try:
                enc2 = engine.encode_batch(ak_in, parallel=True)
                t_enc2 = time.perf_counter()
                l2 = ak.to_layout(enc2)
                same = bool(np.array_equal(np.asarray(l2.offsets.data), offsets)) and bool(
                    np.array_equal(np.asarray(l2.content.data), values)
                )
                timings[f"rep{rep}"]["ak_input"] = {
                    "from_arrow_s": round(t_ak - t, 3),
                    "encode_s": round(t_enc2 - t_ak, 3),
                    "same": same,
                }
            except Exception as exc:  # noqa: BLE001
                timings[f"rep{rep}"]["ak_input"] = {"error": repr(exc)[:300]}
        info["timings"] = timings
        os.sched_setaffinity(0, all_cpus)
        # --- G1: stock ids with the stock row processor, per row, in a fork pool ---
        all_texts = table.column("text").to_pylist()
        _STATE["texts"] = all_texts
        _STATE["process"] = build_text_row_processor(tokenizer, 4096, truncate=False)
        bounds = [(s, min(s + 1000, len(all_texts))) for s in range(0, len(all_texts), 1000)]
        t = time.perf_counter()
        with mp.get_context("fork").Pool(len(all_cpus)) as pool:
            parts = pool.map(_stock_chunk, bounds)
        info["stock_s"] = round(time.perf_counter() - t, 1)
        stock_lengths = np.concatenate([p[0] for p in parts])
        stock_values = np.concatenate([p[1] for p in parts])
        kept_rows = np.flatnonzero(stock_lengths >= 0)
        stock_lengths = stock_lengths[kept_rows]
        giga_lengths = np.diff(offsets) + 1
        info["rows_stock_kept"] = int(len(kept_rows))
        info["rows_giga_kept"] = int(n)
        info["kept_rows_equal_mask"] = bool(
            np.array_equal(kept_rows, np.flatnonzero(pc_valid.to_numpy(zero_copy_only=False)))
        )
        info["tokens_stock"] = int(stock_values.size)
        info["tokens_giga"] = int(out.size)
        if len(stock_lengths) == n:
            bad_len = np.flatnonzero(stock_lengths != giga_lengths)
            info["rows_len_mismatch"] = int(bad_len.size)
            if bad_len.size == 0:
                info["values_equal"] = bool(np.array_equal(stock_values, out))
                if not info["values_equal"]:
                    so = np.concatenate([[0], np.cumsum(stock_lengths)])
                    bad = np.flatnonzero(stock_values != out)
                    rows = np.unique(np.searchsorted(so, bad, side="right") - 1)
                    info["rows_value_mismatch"] = int(rows.size)
                    info["first_bad_rows"] = rows[:5].tolist()
            else:
                so = np.concatenate([[0], np.cumsum(stock_lengths)])
                go = np.concatenate([[0], np.cumsum(giga_lengths)])
                examples = []
                for r in bad_len[:5]:
                    a = stock_values[so[r] : so[r + 1]]
                    b = out[go[r] : go[r + 1]]
                    k = int(np.argmax(a[: min(len(a), len(b))] != b[: min(len(a), len(b))]))
                    text = texts[r]
                    examples.append(
                        {
                            "row": int(r),
                            "len": [len(a), len(b)],
                            "first_diff": k,
                            "stock": a[max(0, k - 3) : k + 6].tolist(),
                            "giga": b[max(0, k - 3) : k + 6].tolist(),
                            "text_len": len(text),
                        }
                    )
                info["examples"] = examples
        report[key] = info
        print(key, json.dumps(info)[:3000], flush=True)
    return report


@app.local_entrypoint()
def main(out: str) -> None:
    report = gates.remote()
    Path(out).write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps(report, indent=1)[:8000])
