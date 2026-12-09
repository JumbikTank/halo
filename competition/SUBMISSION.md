# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: opt-gemma
- Model: google/gemma-4-26B-A4B-it
- Category (optimization tracks): other
- Reference row (optimization tracks): gemma4-26b-a4b-reward-ep8
- Best-use tracks: modal, lovable
- Team lead: @JumbikTank
- Branch of the public fork that holds the final code: opt/gemma-reward-padding-free

## What changed and why

Gemma 4 Reward batches are about half padding, and Halo ran the whole decoder over it: every expert, dense layer and attention row. On text Reward training with TRL's preference collator, `DistributedRewardTrainer` now flattens the right-padded pairs into one row of real tokens, with positions that restart for each pair. The model then builds a per-pair causal mask and Halo's `sdpa_flex_sliding` serves it with block-sparse Flex on sliding layers and per-document attention on global ones. The score is read at each pair's last non-pad token, as the stock head pools it. The path switches itself off where padding could still matter: MoE balancing statistics, tensor, context or pipeline splits, or another attention backend.

## Result

At sequence cap 4,096 and batch 4 on one 8×B300 Modal node, median throughput rose from 4,549.0 to 9,698.1 tokens/s/GPU (2.1319×, +113.19%). Peak allocated memory fell from 198.0 to 104.4 GiB per GPU. All three interleaved pairs used 100 steps and seed 42, and every reference check passed on every repeat.

The bf16 loss trajectory is not bit-identical to the base. A one-B300 check on the pinned checkpoint (`gemma-reward-b300-parity.json`) traces this to bf16 noise amplified by MoE routing; `notes` gives its figures:

- Swapping only the stock path's attention kernel for plain SDPA also moves the bf16 step-1 loss (0.51 and 2.50, against 1.48 and 1.94 for flattening) and flips as many expert routes (25% and 20% of real tokens, against 23% and 19%).
- In fp32, padded and flattened scores and gradients agree.
- Changing one pair leaves every other pair's flattened score bit-identical.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure gemma4-26b-a4b-reward-ep8 --point 4096x4
```

Eight B300 GPUs on one node; about 9 minutes from an empty scratch root and HF cache, the model download and data build included.

## What it builds on

<!-- Anyone else's published work you reused, with links, or "nothing". The same entries as builds_on. -->

No published work's code is reused. The work started from an internal research thread that studied josepha-mayo's public opt-hf Qwen CPU16 data-processing entry (https://github.com/josepha-mayo/halo) for its principle of not computing on unused data; the mechanism here, flattening the right-padded Reward pairs into one row of real tokens with a per-pair causal mask, is our own on Halo's existing code.

## Limits

Enabled only for text Reward on Gemma 4 with TRL's preference collator, `sdpa_flex_sliding`, no MoE balancing and no tensor, context or pipeline split. This measures throughput and memory, not held-out reward accuracy, and bf16 runs are not bit-identical to the base.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @JumbikTank, 2026-12-01
