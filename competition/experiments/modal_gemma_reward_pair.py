"""One private, same-node Gemma Reward reference pair, not a submission result."""

import json
import math
import os
import shutil
import subprocess
import sys
import time
from importlib import import_module
from pathlib import Path

import modal

BASE = "4a6c0a60420262c1da8de11b32277a0d1bc1581b"
MODEL = "google/gemma-4-26B-A4B-it"
MODEL_REVISION = "4d7ae4984b7db7de8f8457170b3f1a419ee76d52"
ROW = "gemma4-26b-a4b-reward-ep8"
POINT = "4096x4"
RENDEZVOUS = ("--rdzv-backend=c10d", "--rdzv-endpoint=127.0.0.1:0", "--local-addr=127.0.0.1", "--max-restarts=0")
FILES = ("halo/trainers/reward/bradley_terry.py", "halo/distributed/expert_parallel/families/gemma4.py")
ENABLED = "Gemma Reward: excluding padding-only routes before expert dispatch"
PATCH = Path("/opt/gemma-reward-candidate")
image = modal.Image.from_registry("public.ecr.aws/whitecircle/halo:blackwell-1.3.0").entrypoint([])
if modal.is_local():
    root = Path(__file__).resolve().parents[2]
    for name in FILES:
        image = image.add_local_file(root / name, str(PATCH / name))
app = modal.App("halo-gemma-reward-private-reference-pair")


def log_line(message: str) -> None:
    sys.stdout.write(message + "\n")
    sys.stdout.flush()


def measure(repo: Path, scratch: Path, side: str, reference, row, point, digests) -> dict:
    launching = import_module("scripts.benchmarks.reference.launching")
    yaml = import_module("yaml")
    out = scratch / side
    out.mkdir()
    settings = launching.launch_env(scratch, row, point, row["steps"], out)
    template = (repo / row["config"]).read_text()
    config = out / "config.yaml"
    config.write_text(launching.render_config(template, settings))
    command = [
        sys.executable, "-m", "torch.distributed.run", f"--nproc-per-node={row['nproc']}", *RENDEZVOUS,
        "scripts/benchmarks/reference/recording.py", row["script"], str(config),
        *launching.launch_overrides(row, yaml.safe_load(template)),
    ]
    env = {**os.environ, **row.get("env", {}), **settings, "HF_DATASETS_CACHE": str(out / "datasets-cache")}
    log_path = out / "launch.log"
    start = time.monotonic()
    log_line(f"Starting {side}: {ROW} {POINT} using Torchrun loopback rendezvous")
    try:
        with log_path.open("wb") as stream:
            subprocess.run(command, check=True, cwd=repo, env=env, stdout=stream, stderr=subprocess.STDOUT, timeout=440)
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired):
        log_line(launching.log_tail(log_path))
        raise
    seconds = time.monotonic() - start
    recording = json.loads(Path(settings["REF_OUT"]).read_text())
    kit = {name: reference.entry_sha256(repo / name) for name in [*reference.kit_files(repo), row["config"]]}
    data = reference.build_measurement(row, point, recording, seconds, digests, kit)
    if (ENABLED in log_path.read_text(errors="replace")) != (side == "candidate"):
        raise RuntimeError(f"{side}: unexpected Gemma padding-pruning activation")
    if recording["num_steps"] != row["steps"] or recording["world_size"] != row["nproc"]:
        raise RuntimeError(f"{side} did not complete the full reference workload")
    keys = ("measured_from_step", "step_times_s", "losses", "grad_norms", "stepped_parameters", "parameter_steps")
    log_line(f"{side} completed: {data['rate']} {data['unit']}")
    return data | {k: recording[k] for k in keys}


def compare(base: dict, candidate: dict) -> dict:
    for key in ("batch_digests_sha256", "data_sha256", "kit", "row", "point", "world_size", "gpu_name", "unit"):
        if base[key] != candidate[key]:
            raise RuntimeError(f"Unmatched reference pair: {key}")
    for key in ("stepped_parameters", "parameter_steps"):
        if base[key] != candidate[key]:
            raise RuntimeError(f"Stock and candidate have different per-rank optimizer participation: {key}")
    for arm in (base, candidate):
        if not (math.isfinite(arm["rate"]) and arm["rate"] > 0):
            raise RuntimeError("Missing finite throughput")
        if not (math.isfinite(arm["step1_loss"]) and math.isfinite(arm["last_loss"])):
            raise RuntimeError("Non-finite reward loss")
    first = abs(base["step1_loss"] - candidate["step1_loss"])
    last = abs(base["last_loss"] - candidate["last_loss"])
    # A screening guard, not a judge result: one pair has no repeat-to-repeat noise estimate.
    if first > max(0.001, 0.01 * abs(base["step1_loss"])) or last > max(0.01, 0.05 * abs(base["last_loss"])):
        raise RuntimeError(f"Reward loss changed outside the diagnostic band: first {first}, last {last}")
    return {"stock": base, "candidate": candidate, "throughput_ratio": candidate["rate"] / base["rate"],
            "loss_abs_delta": {"first": first, "last": last}, "one_pair_only": True}


@app.function(image=image, gpu="B300:8", cpu=16, memory=131072,
              timeout=1080, startup_timeout=25, retries=0, max_containers=1, scaledown_window=2)
def compare_full_step() -> None:
    torch = import_module("torch")
    snapshot_download = import_module("huggingface_hub").snapshot_download

    if torch.cuda.device_count() != 8 or any("B300" not in torch.cuda.get_device_name(i) for i in range(8)):
        raise RuntimeError("Expected one eight-B300 allocation")
    log_line(f"Allocated 8 × {torch.cuda.get_device_name(0)}")
    start = time.monotonic()
    scratch = Path("/tmp/halo-gemma-pair")
    scratch.mkdir()
    os.environ["HF_HOME"] = str(scratch / "hf")
    os.environ["HALO_DATA_ROOT"] = str(scratch)
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    os.environ["EP_DISABLE_GIN"] = "1"
    tarball = scratch / "public-source.tar.gz"
    subprocess.run(["curl", "--fail", "--silent", "--show-error", "--location", "--max-time", "45",
                    "--output", str(tarball), f"https://codeload.github.com/whitecircle/halo/tar.gz/{BASE}"],
                   check=True, timeout=50)
    shutil.unpack_archive(tarball, scratch, filter="data")
    repo = scratch / f"halo-{BASE}"
    os.environ["PYTHONPATH"] = str(repo)
    os.environ["NCCL_SOCKET_IFNAME"] = "lo"
    sys.path.insert(0, str(repo))
    reference = import_module("scripts.benchmarks.reference.compare")
    row = reference._require_row(ROW)
    point = reference.resolve_measure_point(row, POINT)
    log_line("Prefetching the pinned public model once for both arms")
    snapshot_download(MODEL, revision=MODEL_REVISION, token=False, cache_dir=scratch / "hf" / "hub")
    digests = reference.ensure_data(scratch, row, [point.seq], repo)
    os.environ["HF_HUB_OFFLINE"] = "1"
    stock = measure(repo, scratch, "stock", reference, row, point, digests)
    for name in FILES:
        shutil.copyfile(PATCH / name, repo / name)
    candidate = measure(repo, scratch, "candidate", reference, row, point, digests)
    result = compare(stock, candidate) | {"provider_wall_s": time.monotonic() - start, "base": BASE}
    log_line("GEMMA_PRIVATE_PAIR " + json.dumps(result, separators=(",", ":")))


@app.local_entrypoint()
def main() -> None:
    compare_full_step.remote()
