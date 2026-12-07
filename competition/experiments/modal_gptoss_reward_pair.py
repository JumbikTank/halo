"""Private three-pair GPT-OSS Reward reference validation on one B300 node."""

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
MODEL = "unsloth/gpt-oss-20b-BF16"
REVISION = "cc89b3e7fd423253264883a80a4fa5abc619649f"
ROW = "gpt-oss-20b-reward-ep8"
REPEATS = 3
FILES = (
    "halo/trainers/reward/bradley_terry.py",
    "halo/distributed/expert_parallel/families/gpt_oss.py",
    "halo/distributed/expert_parallel/moe_layer/layer.py",
)
PATCH = Path("/opt/gptoss-reward-candidate")
ENABLED = "GPT-OSS Reward: reusing one expert output for identical padding"
RENDEZVOUS = ("--rdzv-backend=c10d", "--rdzv-endpoint=127.0.0.1:0", "--local-addr=127.0.0.1", "--max-restarts=0")
image = modal.Image.from_registry("public.ecr.aws/whitecircle/halo:blackwell-1.3.0").entrypoint([])
if modal.is_local():
    root = Path(__file__).resolve().parents[2]
    for name in FILES:
        image = image.add_local_file(root / name, str(PATCH / name))
app = modal.App("halo-gptoss-reward-private-reference")


def run_reference(repo: Path, scratch: Path, out: Path) -> int:
    reference = import_module("scripts.benchmarks.reference.compare")
    launching = import_module("scripts.benchmarks.reference.launching")
    row = reference._require_row(ROW)
    lengths = [point.seq for point in reference.resolve_row_points(row)]
    reference.ensure_data(scratch, row, lengths, repo)
    os.environ["HF_HUB_OFFLINE"] = "1"
    for name in FILES:
        shutil.copyfile(PATCH / name, repo / name)
    original_launch = launching.launch_command

    def launch_loopback(row, tree, config, overrides=()):
        command = original_launch(row, tree, config, overrides)
        if row["id"] != ROW or command[4:6] != ["--master_addr=127.0.0.1", "--master_port=0"]:
            raise RuntimeError(f"Unexpected GPT-OSS reference launcher: {command}")
        return [*command[:4], *RENDEZVOUS, *command[6:]]

    # The official driver owns warm-up, order, clocks and every check; only torchrun rendezvous differs on Modal.
    with patch.object(launching, "free_port", return_value=0), patch.object(launching, "launch_command", launch_loopback):
        return reference.main([
            "run", ROW, "--base", BASE, "--root", str(scratch), "--out", str(out),
            "--repeats", str(REPEATS), "--timeout", "440",
        ])


def read_traces(out: Path, steps: int) -> dict:
    record_name = import_module("scripts.benchmarks.reference.launching").RECORDING_RESULT
    traces = {}
    for path in sorted(out.glob(f"*/[bh]*/{record_name}")):
        relative = str(path.parent.relative_to(out))
        side = path.parent.name.partition("-")[0]
        recording = json.loads(path.read_text())
        log = path.with_name("launch.log").read_text(errors="replace")
        if (ENABLED in log) != (side == "head"):
            evidence = [line for line in log.splitlines() if "balancing" in line or "attention backend" in line]
            raise RuntimeError(f"{relative}: unexpected activation. Startup: {evidence[-12:]}")
        if recording["num_steps"] != steps or recording["world_size"] != 8:
            raise RuntimeError(f"{relative}: incomplete reference workload")
        keys = ("losses", "grad_norms", "step_times_s", "stepped_parameters", "parameter_steps")
        traces[relative] = {key: recording[key] for key in keys}
    return traces


@app.function(image=image, gpu="B300:8", cpu=16, memory=131072, timeout=2850, startup_timeout=360,
              retries=0, max_containers=1, scaledown_window=2)
def compare() -> dict:
    torch = import_module("torch")
    hub = import_module("huggingface_hub")
    if torch.cuda.device_count() != 8 or not all("B300" in torch.cuda.get_device_name(i) for i in range(8)):
        raise RuntimeError("Expected eight B300 GPUs on one node")
    start = time.monotonic()
    scratch = Path("/tmp/halo-gptoss-reward-reference")
    scratch.mkdir()
    if shutil.disk_usage(scratch).free < 125 << 30:
        raise RuntimeError("Expected at least 125 GiB of free local scratch space")
    os.environ.update(HF_HOME=str(scratch / "hf"), HALO_DATA_ROOT=str(scratch), PYTHONDONTWRITEBYTECODE="1",
                      EP_DISABLE_GIN="1", NCCL_SOCKET_IFNAME="lo")
    repo = scratch / "halo"
    repo.mkdir()
    subprocess.run(["git", "init", "--quiet"], cwd=repo, check=True, timeout=10)
    subprocess.run(["git", "fetch", "--quiet", "--depth=1", "https://github.com/whitecircle/halo.git", BASE],
                   cwd=repo, check=True, timeout=70)
    subprocess.run(["git", "checkout", "--quiet", "--detach", BASE], cwd=repo, check=True, timeout=15)
    os.chdir(repo)
    sys.path.insert(0, str(repo))
    os.environ["PYTHONPATH"] = str(repo)
    sys.stdout.write(f"Prefetching {MODEL} at {REVISION} on {torch.cuda.get_device_name(0)}\n")
    sys.stdout.flush()
    hub.snapshot_download(MODEL, revision=REVISION, token=False, cache_dir=scratch / "hf" / "hub")
    out = scratch / "result"
    status = run_reference(repo, scratch, out)
    result = json.loads((out / "result.json").read_text())
    traces = read_traces(out, result["steps"])
    sys.stdout.write(f"Reference result: pass={result['verdict']['pass']}, recorded arms={len(traces)}\n")
    sys.stdout.flush()
    return {
        "reference": result, "traces": traces, "status": status, "provider_wall_s": time.monotonic() - start,
        "launcher": "public compare.py run, only rendezvous swapped for single-node Modal compatibility",
        "checkout": "pinned public base with exactly three private candidate files overlaid",
    }


@app.local_entrypoint()
def main(receipt: str) -> None:
    Path(receipt).write_text(json.dumps(compare.remote(), indent=2, allow_nan=False) + "\n")
