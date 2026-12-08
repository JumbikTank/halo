"""Measure the bulk gigatoken bake with the unmodified reference kit on a Modal container with one B300 attached.

Per row: one cold ``compare.py measure`` (empty scratch root and HF cache, timed end to end), then ``compare.py run
<row> --base 4a6c0a60 --repeats 3``, then two head launches under own_bake_clock_probe.py for the clock breakdown, all
with HALO_BULK_GIGATOKEN_BAKE=1. The head ships as a git bundle of the local branch named below, so rerunning needs that
bundle at BUNDLE: OWN_BAKE_HEAD=<sha> modal run modal_bulk_bake_kit_b300.py --rows <row,row> --outdir <dir>
"""

import importlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import modal

BASE = "4a6c0a60420262c1da8de11b32277a0d1bc1581b"
HEAD = os.environ.get("OWN_BAKE_HEAD", "")
BRANCH = "opt/own-bulk-bake"
BUNDLE = Path("/tmp/own-bake-work/own-bake.bundle")
PROBE = Path(__file__).with_name("own_bake_clock_probe.py")
FLAG = {"HALO_BULK_GIGATOKEN_BAKE": "1"}

image = modal.Image.from_registry("public.ecr.aws/whitecircle/halo:blackwell-1.3.0").entrypoint([])
if modal.is_local():
    image = image.add_local_file(BUNDLE, "/opt/head.bundle").add_local_file(PROBE, "/opt/own_bake_clock_probe.py")
app = modal.App("halo-bulk-bake-kit-b300")


def git(repo: Path, *args: str) -> str:
    done = subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True, text=True, timeout=300)
    return done.stdout.strip()


def checkout(repo: Path, head: str) -> str:
    """The head checked out clean over the pinned base; returns the judges' isolation diff (empty when clean)."""
    repo.mkdir(parents=True)
    git(repo, "init", "--quiet")
    git(repo, "fetch", "--quiet", "--depth=1", "https://github.com/whitecircle/halo.git", BASE)
    git(repo, "fetch", "--quiet", "/opt/head.bundle", f"{BRANCH}:refs/heads/{BRANCH}")
    git(repo, "checkout", "--quiet", "--detach", head)
    if git(repo, "rev-parse", "HEAD") != head or git(repo, "status", "--porcelain"):
        raise RuntimeError("the head checkout is not the clean pinned commit")
    kit = [
        "scripts/benchmarks/reference",
        "scripts/__init__.py",
        "scripts/benchmarks/__init__.py",
        "tests/__init__.py",
    ]
    return git(repo, "diff", "--stat", BASE, "HEAD", "--", *kit, "tests/common")


def host_facts() -> dict:
    cpuinfo = Path("/proc/cpuinfo").read_text()
    smi = subprocess.run(
        ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
        capture_output=True,
        text=True,
        check=False,
    )
    facts = {
        "cpus_requested": 18,
        "affinity_count": len(os.sched_getaffinity(0)),
        "cpu_count": os.cpu_count(),
        "cpu_model": sorted({line.split(":", 1)[1].strip() for line in cpuinfo.splitlines() if "model name" in line}),
        "gpus": smi.stdout.strip().splitlines(),
    }
    for path in ("/sys/fs/cgroup/cpu.max", "/sys/fs/cgroup/cpu/cpu.cfs_quota_us"):
        if Path(path).is_file():
            facts[path] = Path(path).read_text().strip()
    return facts


def cold_measure(repo: Path, scratch: Path, row: str) -> dict:
    """One ``compare.py measure`` from an empty scratch root and an empty HF cache, timed from launch to exit."""
    root, hf = scratch / "cold-root", scratch / "cold-hf"
    env = {**os.environ, **FLAG, "HF_HOME": str(hf), "HALO_DATA_ROOT": str(root), "PYTHONDONTWRITEBYTECODE": "1"}
    command = [sys.executable, "scripts/benchmarks/reference/compare.py", "measure", row, "--root", str(root)]
    started = time.monotonic()
    done = subprocess.run(command, cwd=repo, env=env, capture_output=True, text=True, timeout=1800, check=False)
    seconds = time.monotonic() - started
    last = (done.stdout.strip().splitlines() or [""])[-1]
    shutil.rmtree(hf, ignore_errors=True)
    return {
        "status": done.returncode,
        "seconds": round(seconds, 1),
        "last_line": last[:2000],
        "stderr_tail": done.stderr[-3000:],
        "command": " ".join(command[1:]),
    }


def profile_head(repo: Path, root: Path, row_id: str, runs: int) -> list[dict]:
    """``runs`` head launches under own_bake_clock_probe.py, each set up as the kit sets up a launch."""
    sys.path.insert(0, str(repo))
    launching = importlib.import_module("scripts.benchmarks.reference.launching")
    rows = importlib.import_module("scripts.benchmarks.reference.rows")
    row = rows.load_rows()[row_id]
    model_dir = launching.resolve_model_dir(row)
    template = (repo / row["config"]).read_text()
    profiles = []
    for index in range(runs):
        run_dir = root / "profile" / row_id / str(index)
        shutil.rmtree(run_dir, ignore_errors=True)
        home, tmp = run_dir / "home", run_dir / "tmp"
        for directory in (run_dir / "input", home, tmp):
            directory.mkdir(parents=True)
        private = run_dir / "input" / rows.sample_path(root, row).name
        os.link(rows.sample_path(root, row), private)
        values = {
            "REF_ROOT": str(root),
            "REF_OUT": str(run_dir / "result.json"),
            "REF_OUTPUT_DIR": str(run_dir / "output"),
            "REF_DATA": str(private),
            "REF_MODEL_DIR": model_dir,
        }
        config = run_dir / "config.yaml"
        config.write_text(launching.render_config(template, values))
        env = {
            **os.environ,
            **FLAG,
            **row["env"],
            **values,
            "HF_DATASETS_CACHE": str(run_dir / "datasets-cache"),
            "HOME": str(home),
            "XDG_CACHE_HOME": str(home / ".cache"),
            "TMPDIR": str(tmp),
            "HALO_DATA_ROOT": str(home / ".cache" / "halo"),
            "PYTHONDONTWRITEBYTECODE": "1",
        }
        env.pop("PYTHONPATH", None)
        command = [sys.executable, "/opt/own_bake_clock_probe.py", row["method"], str(config)]
        done = subprocess.run(command, cwd=repo, env=env, capture_output=True, text=True, timeout=600, check=False)
        lines = (done.stdout + done.stderr).splitlines()
        probe = next((json.loads(line.split(" ", 1)[1]) for line in lines if line.startswith("CLOCK_PROBE ")), None)
        result = json.loads((run_dir / "result.json").read_text()) if (run_dir / "result.json").is_file() else {}
        keep = ("tokenize_s", "load_s", "total_s", "cpu_seconds", "content_sha256")
        profiles.append({"status": done.returncode, "probe": probe, **{k: result[k] for k in keep if k in result}})
    return profiles


@app.function(
    image=image, gpu="B300", cpu=18, memory=65536, timeout=3600, retries=0, max_containers=2, scaledown_window=2
)
def run_row(row: str, head: str, repeats: int) -> dict:
    started = time.monotonic()
    scratch = Path("/tmp/own-bake")
    scratch.mkdir()
    repo, root, out = scratch / "halo", scratch / "root", scratch / "result"
    isolation = checkout(repo, head)
    cold = cold_measure(repo, scratch, row)
    env = {
        **os.environ,
        **FLAG,
        "HF_HOME": str(scratch / "hf"),
        "HALO_DATA_ROOT": str(root),
        "PYTHONDONTWRITEBYTECODE": "1",
    }
    os.environ["HF_HOME"] = env["HF_HOME"]
    command = [
        sys.executable,
        "scripts/benchmarks/reference/compare.py",
        "run",
        row,
        "--base",
        BASE,
        "--root",
        str(root),
        "--out",
        str(out),
        "--repeats",
        str(repeats),
    ]
    done = subprocess.run(command, cwd=repo, env=env, capture_output=True, text=True, timeout=3000, check=False)
    result = json.loads((out / "result.json").read_text()) if (out / "result.json").is_file() else None
    report = subprocess.run(
        [sys.executable, "scripts/benchmarks/reference/compare.py", "report", str(out)],
        cwd=repo,
        env=env,
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )
    profiles = profile_head(repo, root, row, 2) if result is not None else []
    return {
        "row": row,
        "head": head,
        "base": BASE,
        "status": done.returncode,
        "isolation_diff_stat": isolation,
        "cold_measure": cold,
        "result": result,
        "profiles": profiles,
        "report": report.stdout + report.stderr,
        "host": host_facts(),
        "provider_wall_s": round(time.monotonic() - started, 1),
        "stdout_tail": done.stdout[-6000:],
        "stderr_tail": done.stderr[-4000:],
        "command": command[1:],
    }


@app.local_entrypoint()
def main(rows: str, outdir: str, repeats: int = 3) -> None:
    if not HEAD:
        raise SystemExit("set OWN_BAKE_HEAD to the head commit")
    calls = [(row, run_row.spawn(row, HEAD, repeats)) for row in rows.split(",")]
    for row, call in calls:
        receipt = call.get()
        Path(outdir, f"bulk-bake-b300-{row}-receipt.json").write_text(json.dumps(receipt, indent=1) + "\n")
        if receipt["result"] is not None:
            Path(outdir, f"bulk-bake-b300-{row}-result.json").write_text(
                json.dumps(receipt["result"], indent=1) + "\n"
            )
        Path(outdir, f"bulk-bake-b300-{row}-report.txt").write_text(receipt["report"])
        print(row, receipt["status"], receipt["cold_measure"]["seconds"], repr(receipt["isolation_diff_stat"]))  # noqa: T201
