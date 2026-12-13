"""Check training data and logged orders, not held-out accuracy. CPU; no model or network.

Run after the kit's `compare.py data <row>`:
python competition/reward_check.py <root>/data/<row>/s4096/canonical.jsonl <model-snapshot>/tokenizer.json
Use the tokenizer revision named in the result. No text, token IDs, or predictions are printed.
"""

import argparse
import hashlib
import json
import math
from pathlib import Path
from statistics import fmean

from tokenizers import Tokenizer

TOKENIZERS = {
    "4d7ae4984b7db7de8f8457170b3f1a419ee76d52": "cc8d3a0ce36466ccc1278bf987df5f71db1719b9ca6b4118264f45cb627bfe0f",
    "cc89b3e7fd423253264883a80a4fa5abc619649f": "0614fe83cadab421296e664e1f48f4261fa8fef6e03e63bb75c20f38e37d07d3",
}


def check(canonical, snapshot):
    experiments = Path(__file__).resolve().parent / "experiments"
    (receipt,) = experiments.glob("*-reward-b300-clean-replay.json")
    runs = json.loads(receipt.read_bytes())
    kit = runs["reference"]
    if kit != json.loads((experiments / kit["row"] / "result.json").read_bytes()):
        raise ValueError("Not the same comparison")
    (point,) = kit["points"]
    if (kit["world_size"], point["key"], kit["repeats"], kit["steps"]) != (8, "4096x4", 3, 100):
        raise ValueError("Expected the 100-step EP8 row")
    if not all(point["checks"][k]["pass"] for k in ("batch_digests", "order", "data", "finite_loss")):
        raise ValueError("Unmatched batches or invalid losses")
    traces = []
    for side in ("base", "head"):
        for run in point[side + "_launches"]:
            loss = runs["traces"][point["key"] + "/" + Path(run["dir"]).name]["losses"]
            if len(loss) != 100 or not all(math.isfinite(v) and v >= 0 for v in loss):
                raise ValueError("Invalid loss trace")
            if loss[0] != run["step1_loss"] or not math.isclose(fmean(loss[1:]), run["loss_mean"]):
                raise ValueError("Loss trace disagrees with the kit")
            traces.append(loss)
    if len(traces) != 6:
        raise ValueError("Expected all six launches")
    with snapshot.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != TOKENIZERS[kit["model"]["revision"]]:
            raise ValueError("Wrong tokenizer for this row")
    tokenizer = Tokenizer.from_file(str(snapshot))
    digest = hashlib.sha256()
    chosen = rejected = neither = all_strict = neither_strict = 0
    # canonical.py:65 and preference_data.py:132: 32 consecutive pairs per step, chosen then rejected.
    with canonical.open("rb") as data:
        for step in range(100):
            lines = [next(data) for _ in range(64)]
            for line in lines:
                digest.update(line)
            if step < 5:
                continue
            texts = tokenizer.decode_batch(
                [json.loads(line)["input_ids"] for line in lines], skip_special_tokens=False
            )
            flags = ["<|im_end|>" in text for text in texts]
            chosen += sum(flags[::2])
            rejected += sum(flags[1::2])
            n = sum(not (a or b) for a, b in zip(flags[::2], flags[1::2], strict=True))
            neither += n
            # TRL 1.14.2 reward_trainer.py:771. A nonpositive margin costs >= ln(2). Allow down to
            # 0.5 per tie/error for rounding. Union bound over six launches; no independence required.
            possible = min(32, sum(math.floor(64 * loss[step]) for loss in traces))
            all_strict += 32 - possible
            neither_strict += max(0, n - possible)
        if data.read(1) or digest.hexdigest() != kit["data_sha256"]["4096"]:
            raise ValueError("Wrong canonical data for this row")
    return {
        "row": kit["row"],
        "steps": "6-100",
        "pairs": 3040,
        "literal_im_end": {"chosen": chosen, "rejected": rejected, "neither": neither},
        "conditional_min_strict_in_all_six": {"all": all_strict, "neither": neither_strict},
        "assumptions": (
            "Logged loss is the unweighted 32-pair mean with no margin, skipped terms or invalid-loss substitution; "
            "each nonpositive score difference contributes at least 0.5 before division. Training forwards before "
            "each update, not final-model predictions."
        ),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("canonical", type=Path)
    parser.add_argument("tokenizer", type=Path)
    args = parser.parse_args()
    print(json.dumps(check(args.canonical, args.tokenizer), indent=2))
