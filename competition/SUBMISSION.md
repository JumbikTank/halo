# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: opt-hf
- Model: Qwen/Qwen3-4B-Instruct-2507
- Category (optimization tracks): other
- Reference row (optimization tracks): qwen3-4b-offline-grpo-1gpu
- Best-use tracks: <!-- modal, baseten, nebius, openrouter, firecrawl, lovable, white-circle, or none -->
- Team lead: @JumbikTank
- Branch of the public fork that holds the final code: <!-- for example work -->

## What changed and why

Offline GRPO batches are padded twice: prompts on the left, completions on the right. On the full-logits path every linear layer, MLP and the vocabulary projection ran over that padding. `OfflineGRPOTrainer` now flattens each training batch into one row of real tokens with Halo's own `build_packed_rows`. Positions restart for each row, and the FlashAttention varlen boundaries are passed explicitly instead of being inferred. The vocabulary projection runs only at scored positions, and log-probs return to the stock batch-by-completion layout, so the loss code is unchanged. Under RoPE attention depends only on token distance, so restarting positions at 0 changes only rounding. A gate, `padded_rows_refusal`, keeps the stock path wherever packing could change the step: non-flash backends, families whose attention reads row positions or whose isolation Halo has not measured, MoE balancing, and tensor, context or pipeline splits.

## Result

On one B300 at 6,144 tokens, batch 8 rose from 31.2 to 43.5 samples/s/GPU (1.390×). Batch 1 has no padding, so it takes the stock path and stays within noise (5.14 to 5.46 samples/s/GPU, counted as 1.0). That gives a row gain of 1.179× (+17.9%). The run used 3 interleaved repeats per side, 100 steps and seed 42. finite_loss, batch_digests, step1_loss and loss_mean passed on every repeat. Peak allocated memory stayed at 31.4 GiB.

A float64 CPU test (`tests/cpu/trainers/test_offline_grpo_padding_free.py`) runs the stock padded path at its real left-shifted positions against the packed path, on tiny Qwen3 and Muse Glimmer models. Completion log-probs and every gradient of the DAPO loss match. Changing one row leaves every other row's log-probs bit-identical, on CPU and on one B300 with FA4.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure qwen3-4b-offline-grpo-1gpu --point 6144x8
```

One B300; about 3 minutes from an empty scratch root and HF cache, the model download and data build included.

## What it builds on

Halo's own `build_packed_rows` and segment markers. @Droptops' [opt-hf entry](https://github.com/Droptops/halo/tree/fa9ef5eac90c31c2d958f076e59c2692f5b24df2) packs this row's offline GRPO batches the same way on H200 (published Dec 6). No code is reused from it. This change differs in three ways: it keeps the stock bf16 log-prob precision, it refuses MoE balancing and families whose attention reads row positions, and it ships isolation and float64 parity tests.

## Limits

Enabled only on the full-logits offline GRPO path with FlashAttention 2/3/4, for families whose document isolation Halo has measured and whose attention does not read row positions, with no MoE balancing and no tensor, context or pipeline split. bf16 runs are not bit-identical to the base: the packed row restarts positions at 0 and runs other GEMM shapes.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @JumbikTank, 2026-12-01
