# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: opt-gpt-oss
- Model: unsloth/gpt-oss-20b-BF16
- Category (optimization tracks): other
- Reference row (optimization tracks): gpt-oss-20b-reward-ep8
- Best-use tracks: modal, lovable
- Team lead: @JumbikTank
- Branch of the public fork that holds the final code: opt/gptoss-reward-padding

## What changed and why

On the text-only GPT-OSS Reward path, FA4 returns zero attention output for masked queries before the shared output projection. Identical padded rows can therefore reuse one expert output. The original top-k routes still count toward expert balancing.

## Result

At sequence cap 4,096 and batch 4 on one 8×B300 Modal node, median throughput rose from 9,268.0 to 16,745.6 tokens/s/GPU (1.807×, +80.68%). Peak allocated memory fell from 101.5 to 67.3 GiB per GPU. All three interleaved pairs used 100 steps and seed 42, and every reference check passed on every repeat. Step-1 loss was identical on all six launches. Across all 100 steps, the largest gap between a head and a base launch at the same step (0.174, step 3) is smaller than the largest gap between two base launches (0.190, step 3). Mean loss over steps 2–100 is 0.0045, 0.0051 and 0.0074 on the base and 0.0049, 0.0059 and 0.0062 on the head. These are loss-signal checks, not proof of an identical update.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure gpt-oss-20b-reward-ep8 --point 4096x4
```

Eight B300 GPUs on one node; about 8 minutes from an empty scratch root and HF cache, the model download and data build included.

## What it builds on

<!-- Anyone else's published work you reused, with links, or "nothing". The same entries as builds_on. -->

No published work's code is reused. The work started from an internal research thread that studied josepha-mayo's public opt-hf Qwen CPU16 data-processing entry (https://github.com/josepha-mayo/halo) for its principle of not computing on unused data; the mechanism here, letting identical padded rows, whose masked queries FA4 already zeroes, reuse one expert output while their original top-k routes still count toward expert balancing, is our own on Halo's existing code.

## Limits

The path is enabled only for text Reward with BF16, FA4, grouped expert parallelism and native router balancing. Base and head do not produce bit-identical loss trajectories after step 1, and neither does the base against itself from run to run. Across all 100 steps, the largest gap between a head and a base launch at the same step (0.174, step 3) is smaller than the largest gap between two base launches (0.190, step 3). Mean loss over steps 2–100 is 0.0045, 0.0051 and 0.0074 on the base and 0.0049, 0.0059 and 0.0062 on the head. Held-out reward accuracy and final checkpoint parity were not measured.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @JumbikTank, 2026-12-01
