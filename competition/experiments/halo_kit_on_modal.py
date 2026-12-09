"""Run Halo's unmodified reference comparison for your own checkout on Modal.

Halo's Modal examples run the code baked into the image, not your branch. This tool ships your committed HEAD to
the container as a git bundle over the base commit, checks it out clean on top of the public base, and runs the
stock ``scripts/benchmarks/reference/compare.py run <row> --base <base>`` there, then ``compare.py report``.

From the root of your Halo checkout, with your change committed:

    python halo_kit_on_modal.py --row qwen3-4b-offline-grpo-1gpu --base 4a6c0a60 --gpu B300
    python halo_kit_on_modal.py --row gemma4-26b-a4b-reward-ep8 --base 4a6c0a60 --gpu B300:8 --env HALO_MY_SWITCH=1
    python halo_kit_on_modal.py --row inkling2-small-tokenization-cpu16 --base 4a6c0a60 --cpu-row

Each run's result directory lands on the Modal Volume ``halo-kit-results`` (model weights left out) before the report
is read, so a dropped client loses nothing: ``modal volume ls halo-kit-results``. Needs ``pip install modal`` and
``modal setup``; nothing else runs locally besides git.
"""

import argparse
import importlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import modal

HALO_VERSION = "1.3.0"  # the release the competition branch starts from; its image holds every dependency
UPSTREAM = "https://github.com/whitecircle/halo.git"
KIT = "scripts/benchmarks/reference/compare.py"
ARCH = {"B300": "blackwell", "B200": "blackwell", "H200": "hopper", "H100": "hopper"}
# gVisor (Modal's container runtime) starts with 16000-65535; Halo's own port allocator refuses that range.
PORT_RANGE = Path("/proc/sys/net/ipv4/ip_local_port_range")
LINUX_PORT_RANGE = "32768 60999"
CPU_ROW_CPUS = 18  # a CPU row pins 16 map workers; two more for the kit and the launcher
SCRATCH = Path("/tmp/halo-kit")
RESULTS = Path("/results")
WEIGHTS = ("*.safetensors", "*.pt", "*.bin", "*.pth")

app = modal.App("halo-kit")
results = modal.Volume.from_name("halo-kit-results", create_if_missing=True)
images = {
    arch: modal.Image.from_registry(f"public.ecr.aws/whitecircle/halo:{arch}-{HALO_VERSION}").entrypoint([])
    for arch in ("blackwell", "hopper")
}


def git(repo: Path, *args: str) -> str:
    done = subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True, text=True, timeout=600)
    return done.stdout.strip()


def say(*lines: str) -> None:
    """Lines to stdout at once, flushed, so they keep their place among the launches' streamed output."""
    sys.stdout.write("".join(f"[halo-kit] {line}\n" for line in lines))
    sys.stdout.flush()


def checkout(repo: Path, bundle: Path, head: str, base: str, upstream: str) -> None:
    """The head commit checked out clean: the base fetched from upstream, the bundle's commits on top of it."""
    repo.mkdir(parents=True)
    git(repo, "init", "--quiet")
    git(repo, "fetch", "--quiet", "--depth=1", upstream, base)
    git(repo, "fetch", "--quiet", str(bundle), "HEAD:refs/heads/head")
    git(repo, "checkout", "--quiet", "--detach", head)
    if git(repo, "rev-parse", "HEAD") != head or git(repo, "status", "--porcelain"):
        raise RuntimeError(f"the checkout is not the clean commit {head}")


def load_row(repo: Path, row_id: str) -> dict:
    sys.path.insert(0, str(repo))
    rows = importlib.import_module("scripts.benchmarks.reference.rows").load_rows()
    sys.path.remove(str(repo))
    if row_id not in rows:
        raise SystemExit(f"{row_id} is not a row of {KIT}: `python {KIT} list` shows them")
    return rows[row_id]


def run_compare(job: dict) -> dict:
    """The container side: checkout, port range, model, ``compare.py run`` and ``report``, results to the volume."""
    started = time.monotonic()
    repo, root, out, hf = SCRATCH / "halo", SCRATCH / "root", SCRATCH / "result", SCRATCH / "hf"
    SCRATCH.mkdir(parents=True)
    bundle = SCRATCH / "head.bundle"
    bundle.write_bytes(job["bundle"])
    checkout(repo, bundle, job["head"], job["base"], job["upstream"])
    row = load_row(repo, job["row"])
    if (row["launcher"] == "preparation") != job["cpu_row"]:
        kind = "not a CPU row: drop --cpu-row" if job["cpu_row"] else "a CPU row: pass --cpu-row"
        raise SystemExit(f"{job['row']} is {kind}")
    PORT_RANGE.write_text(LINUX_PORT_RANGE)
    gpus = ["none"]
    if job["gpus"]:
        gpus = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True, check=True).stdout.splitlines()
    say(
        f"{job['head'][:12]} over {job['base'][:12]}; ports {PORT_RANGE.read_text().split()}; "
        f"{len(os.sched_getaffinity(0))} CPUs; GPUs: {gpus}"
    )
    env = {**os.environ, "HF_HOME": str(hf), "HALO_DATA_ROOT": str(root), "PYTHONDONTWRITEBYTECODE": "1"}
    if job["gpus"] > 1:
        env |= {"NCCL_SOCKET_IFNAME": "lo", "EP_DISABLE_GIN": "1"}
    env |= job["env"]
    if row["launcher"] != "preparation":
        # A CPU row's launch fetches only the tokenizer files itself; a training row needs the full snapshot.
        model = row["model"]
        say(f"downloading {model['id']}@{model['revision'][:12]} into the container cache")
        hub = importlib.import_module("huggingface_hub")
        hub.snapshot_download(model["id"], revision=model["revision"], cache_dir=hf / "hub")
    command = [
        sys.executable,
        KIT,
        "run",
        job["row"],
        "--base",
        job["base"],
        "--root",
        str(root),
        "--out",
        str(out),
        "--repeats",
        str(job["repeats"]),
        "--timeout",
        str(job["timeout"]),
    ]
    say(" ".join(command[1:]))
    try:
        status = subprocess.run(command, cwd=repo, env=env, check=False, timeout=job["deadline_s"]).returncode
    except subprocess.TimeoutExpired:
        status = None
        say(f"compare.py ran past {job['deadline_s']} s and was stopped; raise --max-hours")
    report = subprocess.run(
        [sys.executable, KIT, "report", str(out)],
        cwd=repo,
        env=env,
        capture_output=True,
        text=True,
        check=False,
        timeout=300,
    )
    saved = RESULTS / f"{job['row']}-{job['head'][:12]}-{int(time.time())}"
    if out.is_dir():
        shutil.copytree(out, saved, ignore=shutil.ignore_patterns(*WEIGHTS))
    saved.mkdir(parents=True, exist_ok=True)
    (saved / "report.txt").write_text(report.stdout + report.stderr)
    (saved / "job.json").write_text(json.dumps({k: v for k, v in job.items() if k != "bundle"}, indent=1) + "\n")
    results.commit()
    result = out / "result.json"
    return {
        "status": status,
        "report": report.stdout + report.stderr,
        "result": json.loads(result.read_text()) if result.is_file() else None,
        "saved": saved.name,
        "provider_wall_s": round(time.monotonic() - started, 1),
    }


def parse_gpu(spec: str) -> tuple[str, int]:
    match = re.fullmatch(r"(B300|B200|H200|H100)(?::([1-8]))?", spec.upper())
    if match is None:
        raise argparse.ArgumentTypeError(f"{spec}: give <B300|B200|H200|H100>[:<1-8>], e.g. B300:8")
    return match[1], int(match[2] or 1)


def parse_env(pair: str) -> tuple[str, str]:
    key, sep, value = pair.partition("=")
    if not sep or not key:
        raise argparse.ArgumentTypeError(f"{pair}: give KEY=VALUE")
    return key, value


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--row", required=True, help="a row of scripts/benchmarks/reference/rows.yaml")
    parser.add_argument("--base", required=True, help="the base commit (must exist upstream and locally)")
    parser.add_argument("--gpu", type=parse_gpu, help="<B300|B200|H200|H100>[:count]; a GPU row needs it")
    parser.add_argument(
        "--cpu-row",
        action="store_true",
        help=f"a CPU (preparation) row: {CPU_ROW_CPUS} CPUs, no GPU unless --gpu attaches one",
    )
    parser.add_argument("--repeats", type=int, default=3, help="compare.py --repeats (it takes at least 3)")
    parser.add_argument(
        "--env",
        type=parse_env,
        action="append",
        default=[],
        metavar="KEY=VAL",
        help="set for compare.py and both sides' launches, e.g. your HALO_* switch; repeatable",
    )
    parser.add_argument("--timeout", type=float, default=1800, help="compare.py --timeout: seconds per launch")
    parser.add_argument("--max-hours", type=float, default=2.0, help="the container's wall clock ceiling")
    parser.add_argument(
        "--secret",
        action="append",
        default=[],
        help="a Modal Secret to attach, e.g. one holding HF_TOKEN for a gated model; repeatable",
    )
    parser.add_argument("--repo", type=Path, default=Path.cwd(), help="your Halo checkout (default: here)")
    parser.add_argument("--upstream", default=UPSTREAM, help="where the container fetches the base commit")
    parser.add_argument("--out", type=Path, help="also write result.json and report.txt to this local directory")
    args = parser.parse_args(argv)
    if args.gpu is None and not args.cpu_row:
        parser.error("a GPU row needs --gpu; a CPU row takes --cpu-row")
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    repo = Path(git(args.repo, "rev-parse", "--show-toplevel"))
    if git(repo, "status", "--porcelain", "--untracked-files=no"):
        raise SystemExit("uncommitted changes: only the committed HEAD ships to Modal, commit them first")
    head = git(repo, "rev-parse", "HEAD")
    base = git(repo, "rev-parse", "--verify", f"{args.base}^{{commit}}")
    if head == base:
        raise SystemExit("HEAD is the base commit: nothing to compare")
    with tempfile.TemporaryDirectory() as tmp:
        bundle = Path(tmp) / "head.bundle"
        git(repo, "bundle", "create", "--quiet", str(bundle), "HEAD", f"^{base}")
        data = bundle.read_bytes()
    kind, count = args.gpu or (None, 0)
    max_s = int(args.max_hours * 3600)
    job = {
        "bundle": data,
        "head": head,
        "base": base,
        "upstream": args.upstream,
        "row": args.row,
        "cpu_row": args.cpu_row,
        "gpus": count,
        "repeats": args.repeats,
        "timeout": args.timeout,
        "env": dict(args.env),
        "deadline_s": max_s - 600,
    }
    function = app.function(
        image=images[ARCH[kind] if kind else "blackwell"],
        gpu=None if kind is None else f"{kind}:{count}",
        cpu=CPU_ROW_CPUS if args.cpu_row else max(8, 2 * count),
        memory=max(65536, 16384 * count),
        timeout=max_s,
        retries=0,
        max_containers=1,
        scaledown_window=2,
        volumes={str(RESULTS): results},
        secrets=[modal.Secret.from_name(name) for name in args.secret],
    )(run_compare)
    hardware = f"{kind}:{count}" if kind else "no GPU"
    say(f"{args.row}: {head[:12]} over {base[:12]}, bundle {len(data) / 1e6:.2f} MB, {hardware}")
    with modal.enable_output(), app.run():
        say(f"app {app.app_id}")
        receipt = function.remote(job)
    say(
        f"compare.py status {receipt['status']}, {receipt['provider_wall_s']} s in the container; "
        f"saved as {receipt['saved']} on volume halo-kit-results"
    )
    sys.stdout.write(f"\n{receipt['report']}")
    if args.out:
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / "report.txt").write_text(receipt["report"])
        if receipt["result"] is not None:
            (args.out / "result.json").write_text(json.dumps(receipt["result"], indent=1) + "\n")
    return 0 if receipt["status"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
