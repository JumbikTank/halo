# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: opt-gpt-oss
- Model: unsloth/gpt-oss-20b-BF16
- Category (optimization tracks): other
- Reference row (optimization tracks): gpt-oss-20b-reward-ep8
- Best-use tracks: <!-- modal, baseten, nebius, openrouter, firecrawl, lovable, white-circle, or none -->
- Team lead: @JumbikTank
- Branch of the public fork that holds the final code: <!-- for example work -->

## What changed and why

On the text-only GPT-OSS Reward path, FA4 returns zero attention output for masked queries before the shared output projection. Identical padded rows can therefore reuse one expert output. The original top-k routes still count toward expert balancing.

## Result

At sequence cap 4,096 and batch 4 on one 8×B300 Modal node, median throughput rose from 9,249.9 to 16,523.7 attended tokens/s/GPU (+78.64%). Peak allocated memory fell from 104.2 to 65.9 GiB per GPU. All three interleaved pairs used 100 steps and seed 42. Every reference check passed and optimizer-participation records matched.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure gpt-oss-20b-reward-ep8 --point 4096x4
```

<!-- GPUs it needs, the GPU type you measured on, and how many minutes it takes. -->

## What it builds on

<!-- Anyone else's published work you reused, with links, or "nothing". The same entries as builds_on. -->

## Limits

The path is enabled only for text Reward with BF16, FA4, grouped expert parallelism and native router balancing. The training loss trajectories are not bit-identical. Held-out reward accuracy and final checkpoint parity were not measured.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @JumbikTank, 2026-12-01
