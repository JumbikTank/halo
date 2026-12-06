"""Private three-pair reference validation of the Gemma Reward expert-padding change."""

import json
import os
import shutil
import subprocess
import sys
import time
from importlib import import_module
from pathlib import Path
from unittest.mock import patch

import modal

BASE = "4a6c0a60420262c1da8de11b32277a0d1bc1581b"
MODEL = "google/gemma-4-26B-A4B-it"
MODEL_REVISION = "4d7ae4984b7db7de8f8457170b3f1a419ee76d52"
ROW = "gemma4-26b-a4b-reward-ep8"
REPEATS = 3
RENDEZVOUS = ("--rdzv-backend=c10d", "--rdzv-endpoint=127.0.0.1:0", "--local-addr=127.0.0.1", "--max-restarts=0")
FILES = ("halo/trainers/reward/bradley_terry.py", "halo/distributed/expert_parallel/families/gemma4.py")
ENABLED = "Gemma Reward: excluding padding-only routes before expert dispatch"
PATCH = Path("/opt/gemma-reward-candidate")
image = modal.Image.from_registry("public.ecr.aws/whitecircle/halo:blackwell-1.3.0").entrypoint([])
if modal.is_local():
    root = Path(__file__).resolve().parents[2]
    for name in FILES:
        image = image.add_local_file(root / name, str(PATCH / name))
app = modal.App("halo-gemma-reward-private-reference")


def log_line(message: str) -> None:
    sys.stdout.write(message + "\n")
    sys.stdout.flush()


def run_reference(repo: Path, scratch: Path, out: Path) -> int:
    sys.path.insert(0, str(repo))
    reference = import_module("scripts.benchmarks.reference.compare")
    launching = import_module("scripts.benchmarks.reference.launching")
    row = reference._require_row(ROW)
    lengths = [point.seq for point in reference.resolve_row_points(row)]
    reference.ensure_data(scratch, row, lengths, repo)
    os.environ["HF_HUB_OFFLINE"] = "1"
    for name in FILES:
        shutil.copyfile(PATCH / name, repo / name)
    original_launch_command = launching.launch_command

    def launch_loopback(row, tree, config, overrides=()):
        command = original_launch_command(row, tree, config, overrides)
        if row["id"] != ROW or command[4:6] != ["--master_addr=127.0.0.1", "--master_port=0"]:
            raise RuntimeError(f"Unexpected Gemma reference launcher: {command}")
        return [*command[:4], *RENDEZVOUS, *command[6:]]

    # Same launch adapter on base and head. The public runner, inputs, timing and checks are unchanged on disk.
    with patch.object(launching, "free_port", return_value=0), patch.object(
        launching, "launch_command", launch_loopback
    ):
        return reference.main([
            "run", ROW, "--base", BASE, "--root", str(scratch), "--out", str(out),
            "--repeats", str(REPEATS), "--timeout", "440",
        ])


@app.function(image=image, gpu="B300:8", cpu=16, memory=131072,
              timeout=2520, startup_timeout=480, retries=0, max_containers=1, scaledown_window=2)
def compare_full_step() -> dict:
    torch = import_module("torch")
    snapshot_download = import_module("huggingface_hub").snapshot_download

    if torch.cuda.device_count() != 8 or any("B300" not in torch.cuda.get_device_name(i) for i in range(8)):
        raise RuntimeError("Expected one eight-B300 allocation")
    log_line(f"Allocated 8 × {torch.cuda.get_device_name(0)}")
    start = time.monotonic()
    scratch = Path("/tmp/halo-gemma-reference")
    scratch.mkdir()
    os.environ["HF_HOME"] = str(scratch / "hf")
    os.environ["HALO_DATA_ROOT"] = str(scratch)
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    os.environ["EP_DISABLE_GIN"] = "1"
    repo = scratch / "halo"
    repo.mkdir()
    subprocess.run(["git", "init", "--quiet"], cwd=repo, check=True, timeout=10)
    subprocess.run(["git", "fetch", "--quiet", "--depth=1", "https://github.com/whitecircle/halo.git", BASE],
                   cwd=repo, check=True, timeout=70)
    subprocess.run(["git", "checkout", "--quiet", "--detach", BASE], cwd=repo, check=True, timeout=15)
    os.environ["PYTHONPATH"] = str(repo)
    os.environ["NCCL_SOCKET_IFNAME"] = "lo"
    os.chdir(repo)
    log_line("Prefetching the pinned public model once for both arms")
    snapshot_download(MODEL, revision=MODEL_REVISION, token=False, cache_dir=scratch / "hf" / "hub")
    out = scratch / "result"
    status = run_reference(repo, scratch, out)
    result = json.loads((out / "result.json").read_text())
    launching = import_module("scripts.benchmarks.reference.launching")
    traces = {}
    for path in sorted(out.glob(f"*/[bh]*/{launching.RECORDING_RESULT}")):
        relative = str(path.parent.relative_to(out))
        side = path.parent.name.partition("-")[0]
        recording = json.loads(path.read_text())
        enabled = ENABLED in path.with_name("launch.log").read_text(errors="replace")
        if enabled != (side == "head"):
            raise RuntimeError(f"{relative}: unexpected Gemma padding-pruning activation")
        if recording["num_steps"] != result["steps"] or recording["world_size"] != 8:
            raise RuntimeError(f"{relative}: incomplete reference workload")
        keys = ("losses", "grad_norms", "step_times_s", "parameter_steps", "stepped_parameters")
        traces[relative] = {key: recording[key] for key in keys}
    log_line(f"Reference result: pass={result['verdict']['pass']}, recorded arms={len(traces)}")
    return {
        "reference": result, "traces": traces, "status": status, "provider_wall_s": time.monotonic() - start,
        "launcher": "public compare.py run, only rendezvous swapped for single-node Modal compatibility",
        "checkout": "pinned public base with exactly two private candidate files overlaid",
    }


@app.local_entrypoint()
def main(receipt: str) -> None:
    result = compare_full_step.remote()
    Path(receipt).write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
