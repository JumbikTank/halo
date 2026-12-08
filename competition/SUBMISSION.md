# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: opt-meta
- Model: meta-models/Muse-Glimmer-30B
- Category (optimization tracks): async-rl
- Reference row (optimization tracks): muse-glimmer-30b-offline-grpo-fsdp2
- Best-use tracks: <!-- modal, baseten, nebius, openrouter, firecrawl, lovable, white-circle, or none -->
- Team lead: @JumbikTank
- Branch of the public fork that holds the final code: <!-- for example work -->

## What changed and why

Offline GRPO batches are padded twice: prompts on the left, completions on the right. On the full-logits path every linear layer, MLP and the vocabulary projection ran over that padding. `OfflineGRPOTrainer` now flattens each training batch into one row of real tokens with Halo's own `build_packed_rows`. Positions restart for each row, and the FlashAttention varlen boundaries are passed explicitly instead of being inferred. The vocabulary projection runs only at scored positions, and log-probs return to the stock batch-by-completion layout, so the loss code is unchanged. Under RoPE attention depends only on token distance, so restarting positions at 0 changes only rounding. A gate, `padded_rows_refusal`, keeps the stock path wherever packing could change the step: non-flash backends, families whose attention reads row positions or whose isolation Halo has not measured, MoE balancing, and tensor, context or pipeline splits.

## Result

On one 8×B300 node at 4,096 tokens and batch 8, throughput rose from 3.28 to 5.88 samples/s/GPU (1.795×, +79.5%), and peak allocated memory fell from 94.7 to 87.5 GiB. The run used 2 interleaved repeats per side, as README allows for this row, with 100 steps and seed 42. finite_loss, batch_digests, step1_loss and loss_mean passed on every repeat. Step-1 loss was −0.127356 on the base and −0.127370 on the head.

A float64 CPU test (`tests/cpu/trainers/test_offline_grpo_padding_free.py`) runs the stock padded path at its real left-shifted positions against the packed path, on tiny Qwen3 and Muse Glimmer models. Completion log-probs and every gradient of the DAPO loss match. Changing one row leaves every other row's log-probs bit-identical, on CPU and on one B300 with FA4.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure muse-glimmer-30b-offline-grpo-fsdp2 --point 4096x8
```

Eight B300 GPUs on one node; about 13 minutes from an empty scratch root and HF cache, the model download and data build included.

## What it builds on

Halo's own `build_packed_rows` and segment markers. @Droptops' [opt-hf entry](https://github.com/Droptops/halo/tree/fa9ef5eac90c31c2d958f076e59c2692f5b24df2) packs Qwen offline GRPO batches the same way on H200 (published Dec 6). No code is reused from it. This change differs in three ways: it keeps the stock bf16 log-prob precision, it refuses MoE balancing and families whose attention reads row positions, and it ships isolation and float64 parity tests that include Muse Glimmer.

## Limits

Enabled only on the full-logits offline GRPO path with FlashAttention 2/3/4, for families whose document isolation Halo has measured and whose attention does not read row positions, with no MoE balancing and no tensor, context or pipeline split. bf16 runs are not bit-identical to the base: the packed row restarts positions at 0 and runs other GEMM shapes.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @JumbikTank, 2026-12-01
