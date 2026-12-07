"""Same-node preview of GPT-OSS Reward, using the untouched reference workload."""

import json
import math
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
POINT = "4096x4"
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
app = modal.App("halo-gptoss-reward-private-pair")


def measure_pair(repo: Path, scratch: Path) -> dict:
    reference = import_module("scripts.benchmarks.reference.compare")
    launching = import_module("scripts.benchmarks.reference.launching")
    row = reference._require_row(ROW)
    point = reference.resolve_measure_point(row, POINT)
    reference.ensure_data(scratch, row, [point.seq], repo)
    os.environ["HF_HUB_OFFLINE"] = "1"
    original_launch = launching.launch_command

    def launch_loopback(row, tree, config, overrides=()):
        command = original_launch(row, tree, config, overrides)
        if row["id"] != ROW or command[4:6] != ["--master_addr=127.0.0.1", "--master_port=0"]:
            raise RuntimeError(f"Unexpected GPT-OSS reference launcher: {command}")
        return [*command[:4], *RENDEZVOUS, *command[6:]]

    arms = {}
    with patch.object(launching, "free_port", return_value=0), patch.object(launching, "launch_command", launch_loopback):
        for name in ("stock", "candidate"):
            if name == "candidate":
                for relative in FILES:
                    shutil.copyfile(PATCH / relative, repo / relative)
            out = scratch / name
            sys.stdout.write(f"Starting {name}: {ROW} {POINT}\n")
            sys.stdout.flush()
            reference.main(["measure", ROW, "--point", POINT, "--root", str(scratch), "--out", str(out),
                            "--timeout", "440"])
            run = json.loads((out / "measure.json").read_text())
            recording = json.loads((out / launching.RECORDING_RESULT).read_text())
            launch_log = (out / "launch.log").read_text(errors="replace")
            enabled = ENABLED in launch_log
            if enabled != (name == "candidate"):
                evidence = [line for line in launch_log.splitlines() if "balancing" in line or "attention backend" in line]
                raise RuntimeError(f"{name}: expected candidate activation only; found {enabled}. Startup: {evidence[-12:]}")
            if run["last_step"] != row["steps"] or run["world_size"] != 8:
                raise RuntimeError(f"{name}: completed {run['last_step']} steps on {run['world_size']} ranks")
            keys = ("losses", "grad_norms", "step_times_s", "stepped_parameters", "parameter_steps")
            arms[name] = run | {key: recording[key] for key in keys}
            sys.stdout.write(f"Completed {name}: {run['rate']} {run['unit']}\n")
            sys.stdout.flush()
    stock, candidate = arms["stock"], arms["candidate"]
    check_names = ("batch_digests_sha256", "data_sha256", "kit", "gpu_name", "point", "row", "unit",
                   "stepped_parameters", "parameter_steps")
    mismatches = [key for key in check_names if stock[key] != candidate[key]]
    finite = all(math.isfinite(loss) for arm in arms.values() for loss in arm["losses"])
    step1 = import_module("scripts.benchmarks.reference.judging").check_step1_loss(
        [stock["step1_loss"]], [candidate["step1_loss"]]
    )
    return arms | {
        "unmatched_fields": mismatches, "finite_losses": finite, "step1_loss_check": step1,
        "throughput_ratio": candidate["rate"] / stock["rate"], "diagnostic_only": True,
        "base": BASE, "model_revision": REVISION, "rendezvous": "same Torchrun loopback adapter on both arms",
    }


@app.function(image=image, gpu="B300:8", cpu=16, memory=131072, timeout=1250, startup_timeout=360,
              retries=0, max_containers=1, scaledown_window=2)
def compare() -> dict:
    torch = import_module("torch")
    hub = import_module("huggingface_hub")
    if torch.cuda.device_count() != 8 or not all("B300" in torch.cuda.get_device_name(i) for i in range(8)):
        raise RuntimeError("Expected eight B300 GPUs on one node")
    start = time.monotonic()
    scratch = Path("/tmp/halo-gptoss-reward-pair")
    scratch.mkdir()
    if shutil.disk_usage(scratch).free < 125 << 30:
        raise RuntimeError("Expected at least 125 GiB of free local scratch space")
    os.environ.update(HF_HOME=str(scratch / "hf"), HALO_DATA_ROOT=str(scratch), PYTHONDONTWRITEBYTECODE="1",
                      EP_DISABLE_GIN="1", NCCL_SOCKET_IFNAME="lo")
    tarball = scratch / "source.tar.gz"
    subprocess.run(["curl", "--fail", "--silent", "--show-error", "--location", "--max-time", "45", "--output",
                    str(tarball), f"https://codeload.github.com/whitecircle/halo/tar.gz/{BASE}"],
                   check=True, timeout=50)
    shutil.unpack_archive(tarball, scratch, filter="data")
    repo = scratch / f"halo-{BASE}"
    os.chdir(repo)
    sys.path.insert(0, str(repo))
    os.environ["PYTHONPATH"] = str(repo)
    sys.stdout.write(f"Prefetching {MODEL} at {REVISION} on {torch.cuda.get_device_name(0)}\n")
    sys.stdout.flush()
    hub.snapshot_download(MODEL, revision=REVISION, token=False, cache_dir=scratch / "hf" / "hub")
    return measure_pair(repo, scratch) | {"provider_wall_s": time.monotonic() - start}


@app.local_entrypoint()
def main(receipt: str) -> None:
    Path(receipt).write_text(json.dumps(compare.remote(), indent=2) + "\n")
