"""Clean reference replay on one Modal B300 node: a candidate commit, stock compare.py, no patches.

Only the container's ephemeral port range changes: gVisor defaults to 16000-65535, which Halo's unmodified
port allocator refuses; modal_port_range_probe.py showed that writing the Linux default restores it.
Build the target's bundle first, at the candidate HEAD: `git bundle create <bundle> HEAD ^<BASE>`.
Then: `modal run --detach modal_reward_clean.py --target gemma-v2 --receipt out.json`. Every run's result directory
lands on the volume halo-reward-receipts before parsing, and result.json is printed to the app log.
"""

import json
import os
import shutil
import subprocess
import sys
import time
from importlib import import_module
from pathlib import Path
from typing import NamedTuple

import modal

BASE = "4a6c0a60420262c1da8de11b32277a0d1bc1581b"
REPEATS = 3
PORT_RANGE = Path("/proc/sys/net/ipv4/ip_local_port_range")


class Target(NamedTuple):
    head: str
    model: str
    revision: str
    row: str
    enabled: str
    bundle: Path
    gpus: int = 8
    launch_timeout: int = 440
    # 2 only for the four long rows README names; competition/relaxed_repeats.py refuses any other row.
    repeats: int = REPEATS
    # HALO_* switches put in front of run.command (README.md:218); the base ignores them.
    env: tuple[tuple[str, str], ...] = ()


TARGETS = {
    "gpt-oss": Target(
        "362f4f635645abb2be2979ed155e0ee5a03918e3", "unsloth/gpt-oss-20b-BF16",
        "cc89b3e7fd423253264883a80a4fa5abc619649f", "gpt-oss-20b-reward-ep8",
        "GPT-OSS Reward: reusing one expert output for identical padding",
        Path("/tmp/halo-gptoss-reward-candidate.bundle"),
    ),
    "gemma": Target(
        "95bb0bfc4d87efd28dd677dd8705d561ab55f4cd", "google/gemma-4-26B-A4B-it",
        "4d7ae4984b7db7de8f8457170b3f1a419ee76d52", "gemma4-26b-a4b-reward-ep8",
        "Gemma Reward: excluding padding-only routes before expert dispatch",
        Path("/tmp/halo-gemma-reward-candidate.bundle"),
    ),
    "gemma-v2": Target(
        "ef4f62cb766ae493f1e4f9bb9a4af60103f73516", "google/gemma-4-26B-A4B-it",
        "4d7ae4984b7db7de8f8457170b3f1a419ee76d52", "gemma4-26b-a4b-reward-ep8",
        "Gemma Reward: scoring right-padded pairs as one padding-free row",
        Path("/tmp/halo-gemma-unpad.bundle"),
    ),
    "qwen-grpo": Target(
        "401576fa3115eee83f088eada10352670891d1ef", "Qwen/Qwen3-4B-Instruct-2507",
        "cdbee75f17c01a7cc42f958dc650907174af0554", "qwen3-4b-offline-grpo-1gpu",
        "Offline GRPO: scoring padded rows as one padding-free row",
        Path("/tmp/halo-grpo-unpad.bundle"), gpus=1,
    ),
    "muse-grpo": Target(
        "401576fa3115eee83f088eada10352670891d1ef", "meta-models/Muse-Glimmer-30B",
        "1297fd7dfeac4598948a5d15886968435c81c2b7", "muse-glimmer-30b-offline-grpo-fsdp2",
        "Offline GRPO: scoring padded rows as one padding-free row",
        Path("/tmp/halo-grpo-unpad.bundle"), launch_timeout=900, repeats=2,
    ),
    "nemotron-grpo": Target(
        "2bebbe3ca0b71686abb5a65804cbe915c73b97a1", "nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16",
        "a9904d24bcc1d289a1950fa9d2b978c47cf903b9", "nemotron-3.5-lightning-offline-grpo-ep8",
        "Offline GRPO: scoring each rank's rows as one packed row",
        Path("/tmp/halo-grpo-packed.bundle"), launch_timeout=900,
    ),
    "qwen-grpo-v2": Target(
        "86a7a21bfed012d4ad4166972b57f03a816e8fbe", "Qwen/Qwen3-4B-Instruct-2507",
        "cdbee75f17c01a7cc42f958dc650907174af0554", "qwen3-4b-offline-grpo-1gpu",
        "Offline GRPO: skipping activation recompute where the step fits in memory",
        Path("/tmp/halo-qwen-v2.bundle"), gpus=1, env=(("HALO_OFFLINE_GRPO_SKIP_RECOMPUTE", "1"),),
    ),
    # v2 without the Qwen3 native rms_norm spec, whose golden under tests/common the judges' isolation check flags.
    "qwen-grpo-v3": Target(
        "b9e113304fa6addba516acb7830a08c3624a5cbe", "Qwen/Qwen3-4B-Instruct-2507",
        "cdbee75f17c01a7cc42f958dc650907174af0554", "qwen3-4b-offline-grpo-1gpu",
        "Offline GRPO: skipping activation recompute where the step fits in memory",
        Path("/tmp/halo-qwen-v3.bundle"), gpus=1, env=(("HALO_OFFLINE_GRPO_SKIP_RECOMPUTE", "1"),),
    ),
    # v3 plus two refusals from the Dec 9 hidden-point audit: routed-expert models stay padded, and the
    # recompute skip needs a flash attention backend. The Qwen3-4B row's measured path is unchanged.
    "qwen-grpo-v4": Target(
        "933feedc13dd4c171e72f296585b8695187d6758", "Qwen/Qwen3-4B-Instruct-2507",
        "cdbee75f17c01a7cc42f958dc650907174af0554", "qwen3-4b-offline-grpo-1gpu",
        "Offline GRPO: skipping activation recompute where the step fits in memory",
        Path("/tmp/halo-qwen-v4.bundle"), gpus=1, env=(("HALO_OFFLINE_GRPO_SKIP_RECOMPUTE", "1"),),
    ),
    # Parked: run only if a rival threatens the Muse entry on the Dec 12-13 check (lead, Dec 8).
    "muse-grpo-v2": Target(
        "39bcef496575b6f40562e30c4bdbfbaa17886327", "meta-models/Muse-Glimmer-30B",
        "1297fd7dfeac4598948a5d15886968435c81c2b7", "muse-glimmer-30b-offline-grpo-fsdp2",
        "Offline GRPO: skipping activation recompute where the step fits in memory",
        Path("/tmp/halo-muse-v2.bundle"), launch_timeout=900, repeats=2,
        env=(("HALO_OFFLINE_GRPO_SKIP_RECOMPUTE", "1"),),
    ),
    # v2 plus the Dec 9 refusals (routed experts stay padded; the skip needs flash). Muse's path is unchanged by them.
    # Lead's go, Dec 10: rivals in opt-meta step time (1.848x, 1.828x) sit above v1's 1.795x.
    "muse-grpo-v3": Target(
        "4d6ac14c6d516a0ec916dc263109b66c2b6b9701", "meta-models/Muse-Glimmer-30B",
        "1297fd7dfeac4598948a5d15886968435c81c2b7", "muse-glimmer-30b-offline-grpo-fsdp2",
        "Offline GRPO: skipping activation recompute where the step fits in memory",
        Path("/tmp/halo-muse-v3.bundle"), launch_timeout=900, repeats=2,
        env=(("HALO_OFFLINE_GRPO_SKIP_RECOMPUTE", "1"),),
    ),
}

image = modal.Image.from_registry("public.ecr.aws/whitecircle/halo:blackwell-1.3.0").entrypoint([])
if modal.is_local():
    for name, target in TARGETS.items():
        if target.bundle.is_file():
            image = image.add_local_file(target.bundle, f"/opt/{name}.bundle")
app = modal.App("halo-reward-clean-replay")
receipts = modal.Volume.from_name("halo-reward-receipts", create_if_missing=True)
RECEIPTS = Path("/receipts")


def git(repo: Path, *args: str, timeout: int = 90) -> str:
    return subprocess.run(["git", *args], cwd=repo, check=True, timeout=timeout, capture_output=True,
                          text=True).stdout.strip()


def checkout(repo: Path, name: str, head: str) -> None:
    repo.mkdir()
    git(repo, "init", "--quiet")
    git(repo, "fetch", "--quiet", "--depth=1", "https://github.com/whitecircle/halo.git", BASE)
    git(repo, "fetch", "--quiet", f"/opt/{name}.bundle", "HEAD:refs/heads/candidate")
    git(repo, "checkout", "--quiet", "--detach", head)
    if git(repo, "rev-parse", "HEAD") != head or git(repo, "status", "--porcelain"):
        raise RuntimeError("Candidate checkout is not the clean pinned commit")


def admit_ports(repo: Path) -> int:
    PORT_RANGE.write_text("32768 60999")
    sys.path.insert(0, str(repo))
    port = import_module("tests.common.ports").free_port()
    sys.path.remove(str(repo))
    return port


def read_traces(repo: Path, out: Path, steps: int, target: Target) -> dict:
    sys.path.insert(0, str(repo))
    record_name = import_module("scripts.benchmarks.reference.launching").RECORDING_RESULT
    traces = {}
    for path in sorted(out.glob(f"*/[bh]*/{record_name}")):
        relative = str(path.parent.relative_to(out))
        side = path.parent.name.partition("-")[0]
        recording = json.loads(path.read_text())
        log = path.with_name("launch.log").read_text(errors="replace")
        if (target.enabled in log) != (side == "head"):
            raise RuntimeError(f"{relative}: candidate activation does not match its side")
        if recording["num_steps"] != steps or recording["world_size"] != target.gpus:
            raise RuntimeError(f"{relative}: incomplete reference workload")
        keys = ("losses", "grad_norms", "step_times_s", "stepped_parameters", "parameter_steps")
        traces[relative] = {key: recording[key] for key in keys}
    return traces


def run_compare(name: str) -> dict:
    target = TARGETS[name]
    torch = import_module("torch")
    hub = import_module("huggingface_hub")
    gpus = range(target.gpus)
    if torch.cuda.device_count() != target.gpus or not all("B300" in torch.cuda.get_device_name(i) for i in gpus):
        raise RuntimeError(f"Expected {target.gpus} B300 GPUs on one node")
    start = time.monotonic()
    scratch = Path("/tmp/halo-reward-clean")
    scratch.mkdir()
    if shutil.disk_usage(scratch).free < 20 * target.gpus << 30:
        raise RuntimeError("Expected at least 20 GiB of free local scratch space per GPU")
    repo = scratch / "halo"
    checkout(repo, name, target.head)
    port = admit_ports(repo)
    env = {**os.environ, "HF_HOME": str(scratch / "hf"), "HALO_DATA_ROOT": str(scratch),
           "PYTHONDONTWRITEBYTECODE": "1", "EP_DISABLE_GIN": "1", "NCCL_SOCKET_IFNAME": "lo", **dict(target.env)}
    print(f"Candidate {target.head[:12]} over {BASE[:12]}; stock allocator picked {port}", flush=True)
    hub.snapshot_download(target.model, revision=target.revision, token=False, cache_dir=scratch / "hf" / "hub")
    out = scratch / "result"
    kit = "scripts/benchmarks/reference/compare.py" if target.repeats >= REPEATS else "competition/relaxed_repeats.py"
    command = [sys.executable, kit, "run", target.row, "--base", BASE, "--root", str(scratch), "--out", str(out),
               "--repeats", str(target.repeats), "--timeout", str(target.launch_timeout)]
    status = subprocess.run(command, cwd=repo, env=env, check=False, timeout=6600).returncode
    # Kept outside the container before any parsing, so a dropped client or a stopped workspace loses nothing.
    saved = RECEIPTS / f"{name}-{target.head[:12]}-{int(time.time())}"
    shutil.copytree(out, saved, ignore=shutil.ignore_patterns("*.safetensors", "*.pt", "*.bin"))
    receipts.commit()
    print(f"Saved {saved.name} on volume halo-reward-receipts; compare.py status {status}", flush=True)
    if (out / "result.json").is_file():
        print("RESULT_JSON " + json.dumps(json.loads((out / "result.json").read_text())), flush=True)
    result = json.loads((out / "result.json").read_text())
    traces = read_traces(repo, out, result["steps"], target)
    receipt = {"reference": result, "traces": traces, "status": status, "provider_wall_s": time.monotonic() - start,
               "head": target.head, "base": BASE, "command": command[1:],
               "environment": "unpatched compare.py; container port range written to 32768 60999 before launch"}
    (saved / "receipt.json").write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n")
    receipts.commit()
    print(f"Reference result: status={status}, pass={result['verdict']['pass']}, arms={len(traces)}", flush=True)
    return receipt


@app.function(image=image, gpu="B300:8", cpu=16, memory=131072, timeout=7200, startup_timeout=480,
              retries=0, max_containers=1, scaledown_window=2, volumes={str(RECEIPTS): receipts})
def compare(name: str) -> dict:
    return run_compare(name)


@app.function(image=image, gpu="B300:1", cpu=8, memory=65536, timeout=3600, startup_timeout=480,
              retries=0, max_containers=1, scaledown_window=2, volumes={str(RECEIPTS): receipts})
def compare_one_gpu(name: str) -> dict:
    return run_compare(name)


@app.local_entrypoint()
def main(target: str, receipt: str) -> None:
    run = compare if TARGETS[target].gpus == 8 else compare_one_gpu
    Path(receipt).write_text(json.dumps(run.remote(target), indent=2, allow_nan=False) + "\n")
