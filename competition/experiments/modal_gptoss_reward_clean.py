"""Clean GPT-OSS Reward replay on one Modal 8xB300 node: the candidate commit, stock compare.py, no patches.

Only the container's ephemeral port range changes: gVisor defaults to 16000-65535, which Halo's unmodified
port allocator refuses; writing the Linux default range restores it.
Build LOCAL_BUNDLE first: `git bundle create /tmp/halo-gptoss-reward-candidate.bundle HEAD ^<BASE>` at HEAD in the
candidate repository, then `modal run modal_gptoss_reward_clean.py --receipt out.json`.
"""

import json
import os
import shutil
import subprocess
import sys
import time
from importlib import import_module
from pathlib import Path

import modal

BASE = "4a6c0a60420262c1da8de11b32277a0d1bc1581b"
HEAD = "362f4f635645abb2be2979ed155e0ee5a03918e3"
MODEL = "unsloth/gpt-oss-20b-BF16"
REVISION = "cc89b3e7fd423253264883a80a4fa5abc619649f"
ROW = "gpt-oss-20b-reward-ep8"
REPEATS = 3
ENABLED = "GPT-OSS Reward: reusing one expert output for identical padding"
BUNDLE = Path("/opt/candidate.bundle")
PORT_RANGE = Path("/proc/sys/net/ipv4/ip_local_port_range")
LOCAL_BUNDLE = Path("/tmp/halo-gptoss-reward-candidate.bundle")

image = modal.Image.from_registry("public.ecr.aws/whitecircle/halo:blackwell-1.3.0").entrypoint([])
if modal.is_local():
    image = image.add_local_file(LOCAL_BUNDLE, str(BUNDLE))
app = modal.App("halo-gptoss-reward-clean-replay")


def git(repo: Path, *args: str, timeout: int = 90) -> str:
    return subprocess.run(
        ["git", *args], cwd=repo, check=True, timeout=timeout, capture_output=True, text=True
    ).stdout.strip()


def checkout(repo: Path) -> None:
    repo.mkdir()
    git(repo, "init", "--quiet")
    git(repo, "fetch", "--quiet", "--depth=1", "https://github.com/whitecircle/halo.git", BASE)
    git(repo, "fetch", "--quiet", str(BUNDLE), "HEAD:refs/heads/candidate")
    git(repo, "checkout", "--quiet", "--detach", HEAD)
    if git(repo, "rev-parse", "HEAD") != HEAD or git(repo, "status", "--porcelain"):
        raise RuntimeError("Candidate checkout is not the clean pinned commit")


def admit_ports(repo: Path) -> int:
    PORT_RANGE.write_text("32768 60999")
    sys.path.insert(0, str(repo))
    port = import_module("tests.common.ports").free_port()
    sys.path.remove(str(repo))
    return port


def read_traces(repo: Path, out: Path, steps: int) -> dict:
    sys.path.insert(0, str(repo))
    record_name = import_module("scripts.benchmarks.reference.launching").RECORDING_RESULT
    traces = {}
    for path in sorted(out.glob(f"*/[bh]*/{record_name}")):
        relative = str(path.parent.relative_to(out))
        side = path.parent.name.partition("-")[0]
        recording = json.loads(path.read_text())
        log = path.with_name("launch.log").read_text(errors="replace")
        if (ENABLED in log) != (side == "head"):
            raise RuntimeError(f"{relative}: candidate activation does not match its side")
        if recording["num_steps"] != steps or recording["world_size"] != 8:
            raise RuntimeError(f"{relative}: incomplete reference workload")
        keys = ("losses", "grad_norms", "step_times_s", "stepped_parameters", "parameter_steps")
        traces[relative] = {key: recording[key] for key in keys}
    return traces


@app.function(
    image=image,
    gpu="B300:8",
    cpu=16,
    memory=131072,
    timeout=3000,
    startup_timeout=360,
    retries=0,
    max_containers=1,
    scaledown_window=2,
)
def compare() -> dict:
    torch = import_module("torch")
    hub = import_module("huggingface_hub")
    if torch.cuda.device_count() != 8 or not all("B300" in torch.cuda.get_device_name(i) for i in range(8)):
        raise RuntimeError("Expected eight B300 GPUs on one node")
    start = time.monotonic()
    scratch = Path("/tmp/halo-gptoss-reward-clean")
    scratch.mkdir()
    if shutil.disk_usage(scratch).free < 125 << 30:
        raise RuntimeError("Expected at least 125 GiB of free local scratch space")
    repo = scratch / "halo"
    checkout(repo)
    admit_ports(repo)
    env = {
        **os.environ,
        "HF_HOME": str(scratch / "hf"),
        "HALO_DATA_ROOT": str(scratch),
        "PYTHONDONTWRITEBYTECODE": "1",
        "EP_DISABLE_GIN": "1",
        "NCCL_SOCKET_IFNAME": "lo",
    }
    hub.snapshot_download(MODEL, revision=REVISION, token=False, cache_dir=scratch / "hf" / "hub")
    out = scratch / "result"
    command = [
        sys.executable,
        "scripts/benchmarks/reference/compare.py",
        "run",
        ROW,
        "--base",
        BASE,
        "--root",
        str(scratch),
        "--out",
        str(out),
        "--repeats",
        str(REPEATS),
        "--timeout",
        "440",
    ]
    status = subprocess.run(command, cwd=repo, env=env, check=False, timeout=2700).returncode
    result = json.loads((out / "result.json").read_text())
    traces = read_traces(repo, out, result["steps"])
    return {
        "reference": result,
        "traces": traces,
        "status": status,
        "provider_wall_s": time.monotonic() - start,
        "head": HEAD,
        "base": BASE,
        "command": command[1:],
        "environment": "unpatched compare.py; container port range written to 32768 60999 before launch",
    }


@app.local_entrypoint()
def main(receipt: str) -> None:
    Path(receipt).write_text(json.dumps(compare.remote(), indent=2, allow_nan=False) + "\n")
