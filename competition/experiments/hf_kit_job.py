"""Run Halo's unmodified reference kit for a committed checkout on Hugging Face Jobs (Hopper image).

The same steps as halo_kit_on_modal.py: the tree's HEAD ships as a git bundle over the base commit, is checked out
clean on top of the public base inside the job, and the stock kit runs there. Everything the job writes (result
directory without weights, the kit's report, every launch log) lands in a private Storage Bucket before the job
ends, and is then copied to --out.

    uvx --with huggingface_hub python hf_kit_job.py --tree ~/hakatonm/wt/qwen --row qwen3-4b-offline-grpo-1gpu \
        --base 4a6c0a60420262c1da8de11b32277a0d1bc1581b --flavor h200 --mode run --repeats 3 \
        --env HALO_OFFLINE_GRPO_SKIP_RECOMPUTE=1 --timeout-min 45 --out results/qwen-h200

Modes: run (compare.py run, at least 3 repeats), preview (competition/relaxed_repeats.py preview run, 1 or 2
repeats; report gives a raw gain and no result block), measure (one launch of the head at --point), pair (one launch of the base,
then one of the head, at --point, on the same host).
"""

import argparse
import json
import os
import re
import shlex
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from huggingface_hub import (
    Volume,
    fetch_job_logs,
    get_token,
    inspect_job,
    run_job,
    whoami,
)

UPSTREAM = "https://github.com/whitecircle/halo.git"
IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
BUCKET = "halo-kit-jobs"
KIT = "scripts/benchmarks/reference/compare.py"
COPY_MARGIN_MIN = 8  # the kit is stopped this long before the job's timeout so results still reach the bucket
SAVE_EVERY_S = 300  # results reach the bucket this often too, so a job cut off without its exit trap loses little
GPUS = {"h200": 1, "h200x2": 2, "h200x4": 4, "h200x8": 8}

JOB_SH = r"""#!/bin/bash
set -uo pipefail
START=$(date +%s)
RUN={run}
export W=/tmp/halo-kit
mkdir -p "$W" && cd "$W"
save() {{
  python3 - "$W/result" "$RUN/result" <<'PY'
import shutil, sys
from pathlib import Path
src, dst = Path(sys.argv[1]), Path(sys.argv[2])
if src.exists():
    shutil.copytree(src, dst, dirs_exist_ok=True,
                    ignore=shutil.ignore_patterns("*.safetensors", "*.pt", "*.bin", "*.pth", "*.arrow", "*.parquet"))
PY
  cp "$W"/*.log "$RUN"/ 2>/dev/null || true
  echo "[halo-kit] saved to $RUN"
}}
saver() {{ while sleep {save_every}; do save >/dev/null 2>&1; done; }}
trap save EXIT
{{
  git init -q halo && cd halo
  git fetch -q --depth=1 {upstream} {base}
  cp "$RUN/head.bundle" "$W/head.bundle" && git fetch -q "$W/head.bundle" HEAD:refs/heads/head
  git checkout -q --detach {head}
  test "$(git rev-parse HEAD)" = {head} && test -z "$(git status --porcelain)" || {{ echo "not the clean commit {head}"; exit 1; }}
  echo "[halo-kit] {head12} over {base12}; ports $(cat /proc/sys/net/ipv4/ip_local_port_range); CPUs $(nproc)"
  nvidia-smi -L
  export HF_HOME="$W/hf" HALO_DATA_ROOT="$W/root" PYTHONDONTWRITEBYTECODE=1 {exports}
  # Variables the kit fingerprints (launching.IDENTITY_ENV_PREFIXES) that HF hosts set differently: unset or fixed so
  # a launch finished on one host is read back on another. None reaches a 1-node launch's numerics.
  unset NVIDIA_CTK_LIBCUDA_DIR NCCL_NET_PLUGIN NCCL_TUNER_PLUGIN TORCH_NCCL_USE_COMM_NONBLOCKING
  export NVIDIA_VISIBLE_DEVICES=all
  {download}
  {pre} || {{ echo "[halo-kit] pre step failed"; exit 1; }}
  {restore}
  # Off the tee pipe (an in-flight sleep would hold it open past the kill) and at low priority (host-bound steps).
  nice -n 19 bash -c "$(declare -f save saver); RUN=$RUN W=$W; saver" >/dev/null 2>&1 & SAVER=$!
  LEFT=$(( {kit_deadline_s} - ($(date +%s) - START) ))
  [ "$LEFT" -gt 60 ] || {{ echo "[halo-kit] no time left for the kit"; exit 1; }}
  echo "[halo-kit] {kit_cmd}"
  timeout "$LEFT" {kit_cmd}
  echo "[halo-kit] kit status $?"
  {report}
  kill "$SAVER" 2>/dev/null
}} 2>&1 | tee "$W/job.log"
"""


def git(tree: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(tree), *args], check=True, capture_output=True, text=True
    ).stdout.strip()


def hf(*args: str) -> str:
    done = subprocess.run(["hf", *args], capture_output=True, text=True, check=False)
    if done.returncode:
        raise SystemExit(f"hf {' '.join(args)} failed:\n{done.stdout}{done.stderr}")
    return done.stdout


def private_bucket(user: str) -> str:
    name = f"{user}/{BUCKET}"
    info = subprocess.run(
        ["hf", "buckets", "info", name, "--json"],
        capture_output=True,
        text=True,
        check=False,
    )
    if info.returncode:
        hf("buckets", "create", BUCKET, "--private")
        info = subprocess.run(
            ["hf", "buckets", "info", name, "--json"],
            capture_output=True,
            text=True,
            check=True,
        )
    if json.loads(info.stdout).get("private") is not True:
        raise SystemExit(f"bucket {name} is not private:\n{info.stdout}")
    return name


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument(
        "--tree",
        type=Path,
        required=True,
        help="a Halo checkout with the change committed on HEAD",
    )
    p.add_argument("--row", required=True)
    p.add_argument("--base", required=True, help="the full base commit sha")
    p.add_argument("--flavor", choices=sorted(GPUS), required=True)
    p.add_argument(
        "--mode",
        choices=("run", "relaxed", "preview", "measure", "pair"),
        default="run",
        help="relaxed: competition/relaxed_repeats.py run, for the rows README allows at 2 repeats",
    )
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--point", help="<seq>x<batch>, for --mode measure")
    p.add_argument(
        "--points",
        default="all",
        help="compare.py run --points: all, or a comma list of <seq>x<batch> keys (batch may be max)",
    )
    p.add_argument(
        "--resume",
        action="append",
        default=[],
        metavar="RUN_ID",
        help="seed the kit's --out with an earlier run's saved results (same head, base and kit; repeatable);"
        " compare.py reads back every launch that finished under the same identity and runs only the rest",
    )
    p.add_argument(
        "--env",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="for both sides' launches",
    )
    p.add_argument(
        "--timeout-min",
        type=int,
        required=True,
        help="hard job timeout, minutes (caps the cost)",
    )
    p.add_argument("--out", type=Path, required=True)
    p.add_argument(
        "--launch-timeout",
        type=int,
        default=1800,
        help="compare.py --timeout, seconds per launch",
    )
    p.add_argument(
        "--pair-base",
        help="for --mode pair: the commit the first launch runs (default --base); any commit between --base and the head",
    )
    p.add_argument(
        "--pre",
        default="true",
        help="a shell step after the model download and before the kit, in the checkout (e.g. a weight conversion)",
    )
    return p.parse_args()


def main() -> None:
    a = parse_args()
    tree = a.tree.expanduser().resolve()
    if git(tree, "status", "--porcelain", "--untracked-files=no"):
        raise SystemExit(
            f"{tree} has uncommitted changes; only the committed HEAD ships"
        )
    head = git(tree, "rev-parse", "HEAD")
    base = git(tree, "rev-parse", a.base)
    git(tree, "merge-base", "--is-ancestor", base, head)
    env = dict(item.split("=", 1) for item in a.env)
    if (
        GPUS[a.flavor] > 1
    ):  # the settings our 8-GPU Modal replays ran with, on both sides
        env = {"NCCL_SOCKET_IFNAME": "lo", "EP_DISABLE_GIN": "1", **env}
    user = whoami()["name"]
    bucket = private_bucket(user)
    run_id = f"{a.row}-{head[:12]}-{a.mode}{'-' + a.point if a.point else ''}-{a.flavor}-{int(time.time())}-{os.urandom(3).hex()}"
    root, out = "$W/root", "$W/result"
    if a.mode == "run":
        kit = f"python {KIT} run {a.row} --base {base} --repeats {a.repeats} --points {shlex.quote(a.points)}"
        kit += f" --root {root} --out {out}"
    elif a.mode in ("relaxed", "preview"):
        sub = "run" if a.mode == "relaxed" else "preview run"
        kit = f"python competition/relaxed_repeats.py {sub} {a.row} --base {base} --repeats {a.repeats}"
        kit += f" --root {root} --out {out}"
    elif a.mode == "measure":
        if not a.point:
            raise SystemExit("--mode measure needs --point")
        kit = (
            f"python {KIT} measure {a.row} --point {a.point} --root {root} --out {out}"
        )
    else:  # pair: one launch of the base checkout, then one of the head, on the same host
        pair_base = git(tree, "rev-parse", a.pair_base) if a.pair_base else base
        git(tree, "merge-base", "--is-ancestor", base, pair_base)
        git(tree, "merge-base", "--is-ancestor", pair_base, head)
        if not a.point:
            raise SystemExit("--mode pair needs --point")
        one = f"python {KIT} measure {a.row} --point {a.point} --root {root} --timeout {a.launch_timeout}"
        kit = (
            f"bash -c 'git worktree add -q --detach $W/base {pair_base} && (cd $W/base && {one} --out {out}/base)"
            f" && {one} --out {out}/head'"
        )
    if a.mode != "pair":
        kit += f" --timeout {a.launch_timeout}"
    report = (
        "true"
        if a.mode in ("measure", "pair")
        else f'python {KIT} report "$W/result" | tee "$W/report.log"'
    )
    download = (
        "python3 -c \"import importlib,sys; sys.path.insert(0,'.'); "
        "m=importlib.import_module('scripts.benchmarks.reference.rows').load_rows()['"
        + a.row
        + "']['model']; "
        "from huggingface_hub import snapshot_download as d; "
        "print('[halo-kit] model', m['id'], m['revision'][:12]); "
        "d(m['id'], revision=m['revision'], cache_dir='" + "$W/hf/hub" + "')\""
    )
    script = JOB_SH.format(
        run=f"/outputs/runs/{run_id}",
        upstream=UPSTREAM,
        base=base,
        head=head,
        head12=head[:12],
        base12=base[:12],
        exports=" ".join(f"{k}={shlex.quote(v)}" for k, v in env.items()),
        download=download,
        pre=a.pre,
        kit_cmd=kit,
        kit_deadline_s=max(60, (a.timeout_min - COPY_MARGIN_MIN) * 60),
        save_every=SAVE_EVERY_S,
        restore=" && ".join(
            ['mkdir -p "$W/result"']
            + [
                f'{{ cp -r "/outputs/runs/{run}/result/." "$W/result/" && echo "[halo-kit] resumed from {run}"; }}'
                for run in a.resume
            ]
        )
        + ' || { echo "[halo-kit] a --resume run has no saved results"; exit 1; }',
        report=report,
    )
    with tempfile.TemporaryDirectory() as tmp:
        bundle, job_sh = Path(tmp) / "head.bundle", Path(tmp) / "job.sh"
        git(tree, "bundle", "create", str(bundle), "HEAD", f"^{base}")
        job_sh.write_text(script, encoding="utf-8")
        for f in (bundle, job_sh):
            hf("buckets", "cp", str(f), f"hf://buckets/{bucket}/runs/{run_id}/{f.name}")
    job = run_job(
        image=IMAGE,
        command=["bash", f"/outputs/runs/{run_id}/job.sh"],
        flavor=a.flavor,
        timeout=f"{a.timeout_min}m",
        name=re.sub(r"[^A-Za-z0-9_-]", "-", run_id)[:60],
        secrets={"HF_TOKEN": get_token()},
        volumes=[Volume(type="bucket", source=bucket, mount_path="/outputs")],
    )
    print(
        f"job {job.id} {job.url} run {run_id} timeout {a.timeout_min} min", flush=True
    )
    while True:
        stage = inspect_job(job_id=job.id).status.stage
        if stage in ("COMPLETED", "ERROR", "CANCELED", "DELETED"):
            break
        time.sleep(30)
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "job-console.log").write_text(
        "\n".join(fetch_job_logs(job_id=job.id)), encoding="utf-8"
    )
    hf("buckets", "sync", f"hf://buckets/{bucket}/runs/{run_id}", str(a.out))
    (a.out / "job.json").write_text(
        json.dumps(
            {
                "job": job.id,
                "stage": stage,
                "run": run_id,
                "head": head,
                "base": base,
                "flavor": a.flavor,
                "mode": a.mode,
                "env": env,
                "timeout_min": a.timeout_min,
            },
            indent=1,
        ),
        encoding="utf-8",
    )
    print(f"job {job.id} {stage}; files in {a.out}")
    sys.exit(0 if stage == "COMPLETED" else 1)


if __name__ == "__main__":
    main()
