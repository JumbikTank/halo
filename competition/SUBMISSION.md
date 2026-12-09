# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: opt-hf
- Model: Qwen/Qwen3-4B-Instruct-2507
- Category (optimization tracks): other
- Reference row (optimization tracks): qwen3-4b-offline-grpo-1gpu
- Best-use tracks: modal, lovable
- Team lead: @JumbikTank
- Branch of the public fork that holds the final code: opt/qwen-offline-grpo

## What changed and why

Offline GRPO batches are padded twice: prompts on the left, completions on the right. On the full-logits path every linear layer, MLP and the vocabulary projection ran over that padding. `OfflineGRPOTrainer` now flattens each training batch into one row of real tokens with Halo's own `build_packed_rows`. Positions restart for each row, and the FlashAttention varlen boundaries are passed explicitly. The vocabulary projection runs only at scored positions, and log-probs return to the stock batch-by-completion layout, so the loss code is unchanged. Under RoPE attention depends only on token distance, so restarting positions at 0 changes only rounding. A gate, `padded_rows_refusal`, keeps the stock path, and logs why, wherever packing could change the step: non-flash backends, families whose attention reads row positions or whose isolation Halo has not measured, models with routed experts (bf16 routing can flip with the flattened row's GEMM shapes), and tensor, context or pipeline splits.

Three smaller changes cut the rest of the step's work without changing what it computes:

- `HALO_OFFLINE_GRPO_SKIP_RECOMPUTE=1` turns the decoder layers' checkpointing off for one forward and backward when the micro-batch's activations fit in device memory with 15% headroom, and restores it after. The bound uses the padded token count, so on one GPU the decision needs no extra host sync; across ranks it costs one all-reduce per micro-batch, and all ranks take the same decision. The flag is refused with the checkpointing plan and skipped for routed-expert models, pipeline runs and attention backends other than flash, the one the bound was measured with. With deterministic kernels the loss and every gradient are `torch.equal` to the recomputing run.
- Offline GRPO collects and freezes the GC heap at train start and unfreezes it at the end, so a full collection no longer scans the model's Python objects mid-run.
- With one process and Halo's `AdamWBF16`, the gradient clip computes torch's norm and coefficient as `clip_grad_norm_` does and hands the coefficient to the optimizer's fused kernel, which applies it as the multiply would, instead of first multiplying every gradient in a separate pass. On a B300 over 3 steps, parameters and both moments are bitwise equal to clip-then-step. Any other optimizer, an infinite threshold, a loss scaler or a parallel run keeps the stock clip.
- A batch with no padding (at batch 1, every batch) now also takes the padding-free varlen forward with a one-segment varlen set, so transformers no longer runs its per-layer packed-row check: 36 fewer device syncs per step. The FA4 forward is bitwise equal; the backward differs at rounding level, as two dense FA4 backwards do.
- On Hopper the script's padded-batch default is SDPA, which reads no varlen boundaries, so the gate kept the stock path there: the previous commit measured 1.011× on one H200. Where the run pins no attention, scores full logits and the gate admits the checkpoint but for its attention, the script now asks for the loader's flash pick instead, FlashAttention 3 on Hopper (`padded_rows_refusal_before_load`). On Blackwell the request is unchanged, and an SDPA default chosen there (a checkpoint FA4's varlen kernels refuse) is kept.

At batch 8 the step is GPU-bound: packing gives the larger share of the gain there, and no longer recomputing a forward in backward most of the rest. Batch 1 is plausibly bound by the host: its base rate varies across hosts, so compare the two sides of one run only. A same-host A/B against the previous commit 933feedc measured 1.043× on the batch-1 median step and about 1.023× at batch 8.

## Result

On one H200 at 6,144 tokens, batch 1 rose from 5.44 to 7.71 samples/s/GPU (1.418×) and batch 8 from 11.5 to 36.9 (3.203×), a row gain of 2.131× (+113.1%), from 7.91 to 16.9, both points outside noise. The run used 3 interleaved repeats per side, 100 steps and seed 42. finite_loss, batch_digests, step1_loss and loss_mean passed on every repeat. Peak allocated memory is 31.5 GiB at batch 1 on both sides and 45.7 GiB at batch 8 on the head (31.6 on the base): the head keeps the activations it no longer recomputes. The same commit measured 1.862× on one B300 (7.23 → 12.1 and 32.1 → 66.2; `qwen3-4b-offline-grpo-1gpu-a8e4cd3e-b300/`), where the base already runs FlashAttention 4. The previous commit 73295475 measured 1.781× on another B300 and 1.011× on one H200; its results stay in `qwen3-4b-offline-grpo-1gpu-73295475/` and `qwen3-4b-offline-grpo-1gpu-73295475-h200/`.

A float64 CPU test (`tests/cpu/trainers/test_offline_grpo_padding_free.py`) runs the stock padded path at its real left-shifted positions against the packed path, on tiny Qwen3 and Muse Glimmer models, including batches with no padding and a lone row: completion log-probs and every gradient of the DAPO loss match. Changing one row leaves every other row's log-probs bit-identical, on CPU and on one B300 with FA4 (`qwen-offline-grpo-b300-isolation.json`, run on the packing commit 401576fa). `tests/cpu/trainers/test_offline_grpo_skip_recompute.py` checks that skipping recompute leaves log-probs, loss and every gradient `torch.equal`, that a step that does not fit still recomputes, and that two ranks take the same decision. `tests/cpu/optimizers/test_single_device_clip_hand_off.py` checks that the clip hand-off leaves weights and both moments `torch.equal` to clip-then-step.

## How to reproduce

```bash
git clone -b opt/qwen-offline-grpo https://github.com/JumbikTank/halo && cd halo
pip install whitehalo==1.3.0 && whitehalo setup
whitehalo shell --scratch /mnt/scratch --env HALO_OFFLINE_GRPO_SKIP_RECOMPUTE=1 -- python scripts/benchmarks/reference/compare.py measure qwen3-4b-offline-grpo-1gpu --point 6144x8
```

One H200 (or one B300); about 6 minutes from an empty scratch root and HF cache, the model download and data build included.

## What it builds on

Halo's own `build_packed_rows`, segment markers, one-document varlen helper and `AdamWBF16` deferred clip scale. @Droptops' [opt-hf entry](https://github.com/Droptops/halo/tree/fa9ef5eac90c31c2d958f076e59c2692f5b24df2) packs this row's offline GRPO batches the same way on H200 (published Dec 6). No packing code is reused from it. This change keeps the stock bf16 log-prob precision, refuses routed-expert models and families whose attention reads row positions, and ships isolation and float64 parity tests. Skipping recompute adapts @Droptops' [scoped uncheckpointing of decoder layers](https://github.com/Droptops/halo/blob/fa9ef5eac90c31c2d958f076e59c2692f5b24df2/halo/models/families/qwen3.py#L160-L227), rewritten on Halo's `gradient_checkpointing_plan` layer flags with a memory bound that ranks agree on. Giving a lone document its varlen set follows the same idea in their [final entry](https://github.com/Droptops/halo/tree/488d05adecf33802d794096445e46b13fb57cc41), using Halo's own helper. Taking FlashAttention 3 in place of Hopper's SDPA for these rows is also their idea (their final entry upgrades the default Hopper SDPA to FlashAttention-3 varlen inside a trainer-scoped context); ours asks the loader for its flash pick before the load, from the same gate that decides the packing. Freezing the GC heap is CPython's [`gc.freeze`](https://docs.python.org/3/library/gc.html#gc.freeze). Their entry reports 2.090× on one H200 (1.449 at batch 1, 3.015 at batch 8).

The single-process clip hand-off follows @mevlanayalcin's opt-hf branch, which had it first: [`_install_single_gpu_deferred_clip`](https://github.com/mevlanayalcin/halo/commit/1f7a4c89a36de34623c0ab15da23c9f8f28322fe) defers the clip into `AdamWBF16`'s fused step on one GPU, through the same Halo `defer_grad_scale` route and from the same branch of the mode setup as ours (commit dated Dec 6, public Dec 7; we read it on Dec 7 and pushed ours on Dec 9). The idea and its place in Halo are theirs. What we add: torch's own norm and coefficient, op for op, so the step is bitwise torch's clip then step; a fallback under a loss scaler; and the bitwise test.

## Limits

Packing is enabled only on the full-logits offline GRPO path with FlashAttention 2/3/4, for families without routed experts whose document isolation Halo has measured and whose attention does not read row positions, with no tensor, context or pipeline split; routed-expert models stay on the padded path. Off Blackwell the script asks for the loader's flash pick in place of the padded SDPA default only where the run pins no attention; a pinned attention is kept. Recompute skipping needs the HALO_ flag and a flash attention backend, refuses routed-expert models, pipeline runs and the checkpointing plan, and engages only when the step fits with 15% headroom; it raises peak memory by the activations it keeps. The clip hand-off applies only to one process with no parallel mode, `AdamWBF16`, a finite threshold and no loss scaler; on that route `on_pre_optimizer_step` callbacks see unclipped gradients. bf16 runs are not bit-identical to the base: the packed row restarts positions at 0 and runs other GEMM shapes, and on Hopper another attention kernel.

step1_loss on H200: the head's step-1 loss is 5.6e-4 lower than the base's at batch 1 (6% of the kit's ±8.7e-3 band) and 1.1e-4 higher at batch 8 (0.11476 against 0.11465, 10% of the ±1.15e-3 band), from bf16 rounding of the packed forward on another attention kernel. The kit's band is 1% of the base's step-1 loss with no absolute floor, so at a batch whose base step-1 loss is near zero (estimated, not measured: batch 15 or 16 at 6,144 tokens, which the stock kit cannot select on this row) rounding alone could exceed it.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @JumbikTank, 2026-12-01
