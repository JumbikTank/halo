# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: opt-gemma
- Model: google/gemma-4-26B-A4B-it
- Category (optimization tracks): other
- Reference row (optimization tracks): gemma4-26b-a4b-reward-ep8
- Best-use tracks: <!-- modal, baseten, nebius, openrouter, firecrawl, lovable, white-circle, or none -->
- Team lead: @JumbikTank
- Branch of the public fork that holds the final code: <!-- for example work -->

## What changed and why

Padded tokens in a text-only Reward batch do not contribute to its Bradley-Terry score, but Halo still sent them to experts. The change masks those routes before expert dispatch. Where padding was the only work a sender gave an expert bank, one original route stays so the bank still receives its zero-gradient optimizer update.

## Result

At sequence cap 4,096 and batch 4 on one 8×B300 Modal node, the median rose from 4,573.8 to 5,370.5 attended tokens/s/GPU (+17.42%). Peak allocated memory fell from 197.3 to 161.2 GiB per GPU. All three interleaved pairs used 100 steps and seed 42. The stock kit passed all checks on every repeat, and its optimizer-participation records matched.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure gemma4-26b-a4b-reward-ep8 --point 4096x4
```

<!-- GPUs it needs, the GPU type you measured on, and how many minutes it takes. -->

## What it builds on

<!-- Anyone else's published work you reused, with links, or "nothing". The same entries as builds_on. -->

## Limits

The path is enabled only for the stock text Reward collator with BF16 grouped expert parallelism, no router balancing and no gradient checkpointing. This measures throughput and memory, not held-out reward accuracy. The loss trajectories are not bit-identical.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @JumbikTank, 2026-12-01
