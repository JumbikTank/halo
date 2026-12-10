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

Smaller changes cut the rest of the step's work without changing what it computes:

- `HALO_OFFLINE_GRPO_SKIP_RECOMPUTE=1` turns the decoder layers' checkpointing off for one forward and backward when the micro-batch's activations fit in device memory with 15% headroom, and restores it after. The bound counts the tokens the forward runs: the real tokens where the rows flatten, the padded count otherwise. On one GPU the decision needs no extra host sync; across ranks it costs one all-reduce per micro-batch, and all ranks take the same decision. The flag is refused with the checkpointing plan and skipped for routed-expert models, pipeline runs and attention backends other than flash, the one the bound was measured with. With deterministic kernels the loss and every gradient are `torch.equal` to the recomputing run.
- Offline GRPO collects and freezes the GC heap at train start and unfreezes it at the end, so a full collection no longer scans the model's Python objects mid-run.
- With one process and Halo's `AdamWBF16`, the gradient clip computes torch's norm and coefficient as `clip_grad_norm_` does and hands the coefficient to the optimizer's fused kernel, which applies it as the multiply would, instead of first multiplying every gradient in a separate pass. On a B300 over 3 steps, parameters and both moments are bitwise equal to clip-then-step. Any other optimizer, an infinite threshold, a loss scaler or a parallel run keeps the stock clip.
- A batch with no padding (at batch 1, every batch) now also takes the padding-free varlen forward with a one-segment varlen set, so transformers no longer runs its per-layer packed-row check: 36 fewer device syncs per step. On B300, the FA4 forward is bitwise equal; the backward differs at rounding level, as two dense FA4 backwards do.
- On Hopper the script's padded-batch default is SDPA, which reads no varlen boundaries, so the gate kept the stock path there: an earlier commit measured 1.011× on one H200. Where the run pins no attention, scores full logits and the gate admits the checkpoint but for its attention, the script now asks for the loader's flash pick instead, FlashAttention 3 on Hopper (`padded_rows_refusal_before_load`). On Blackwell the request is unchanged, and an SDPA default chosen there (a checkpoint FA4's varlen kernels refuse) is kept.
- After packing, batch 1 on H200 was bound by the host: a profile counted about 2,650 kernels per step, and the forward took about 75 ms of host time for 8 ms of GPU time. On Hopper, offline GRPO now runs Qwen3's dense decoder layer as one `torch.compile`d function of transformers' own layer math (`halo/models/packed_decoder_layers.py`), with FlashAttention 3's forward and backward called as a custom op pair (`halo/models/attention/fa3_varlen.py`). The trainer warms it on rows of 17, 1,600 and 4,095 tokens when it is built, so no measured step compiles. It serves every grad-enabled forward under 131,072 q head-rows (tokens × heads): every step at batch 1, and batch 8's shorter steps. Longer calls keep the eager layers (see Limits for why).
- `AdamWBF16` steps up to 256 bf16 tensors per launch on sm_90 too, as it already did on B200/B300, bit-identical to one tensor per launch.

On B300 at batch 8 packing alone gave 1.39× and the recompute skip most of the rest; on H200 the gain also includes FlashAttention 3 replacing SDPA, which no run isolates. Sizing the recompute bound by real tokens lets the long padded steps skip recompute too (one H200, batch 8: steps 6 to 100 took 21.57 s before and 19.90 s after). At batch 1, in developer runs on one H200, the median step fell from 131.7 ms to 91.9 ms with the compiled layer and the multi-tensor optimizer launch.

## Result

On one H200 at 6,144 tokens, batch 1 rose from 4.50 to 10.6 samples/s/GPU (2.365×) and batch 8 from 11.5 to 39.5 (3.446×), a row gain of 2.855× (+185.5%), from 7.18 to 20.5, both points outside noise. The run used 3 interleaved repeats per side, 100 steps and seed 42. finite_loss, batch_digests, step1_loss and loss_mean passed on every repeat. Peak allocated memory is 31.5 GiB at batch 1 on both sides and 46.0 GiB at batch 8 on the head (31.6 on the base): the head keeps the activations it no longer recomputes. Earlier runs (38edabd3, a8e4cd3e on H200 and B300, 73295475) are listed with their directories in the manifest's `notes`.

A float64 CPU test (`tests/cpu/trainers/test_offline_grpo_padding_free.py`) runs the stock padded path at its real left-shifted positions against the packed path, on tiny Qwen3 and Muse Glimmer models, including batches with no padding and a lone row: completion log-probs and every gradient of the DAPO loss match. Changing one row leaves every other row's log-probs bit-identical, on CPU and on one B300 with FA4 (`qwen-offline-grpo-b300-isolation.json`, run on the packing commit 401576fa). `tests/cpu/models/test_packed_decoder_layers.py` checks in float64 that the compiled layer's math over a row of several documents gives transformers' own layer run on each document alone, output and every gradient, and that its gate refuses layers it does not compute. `tests/cpu/trainers/test_offline_grpo_skip_recompute.py` checks that skipping recompute leaves log-probs, loss and every gradient `torch.equal`, that a step that does not fit still recomputes, and that two ranks take the same decision. `tests/cpu/optimizers/test_single_device_clip_hand_off.py` checks that the clip hand-off leaves weights and both moments `torch.equal` to clip-then-step.

## How to reproduce

```bash
git clone -b opt/qwen-offline-grpo https://github.com/JumbikTank/halo && cd halo
pip install whitehalo==1.3.0 && whitehalo setup
whitehalo shell --scratch /mnt/scratch --env HALO_OFFLINE_GRPO_SKIP_RECOMPUTE=1 -- python scripts/benchmarks/reference/compare.py measure qwen3-4b-offline-grpo-1gpu --point 6144x8
```

One H200; about 6 minutes from an empty scratch root and HF cache, the model download and data build included. On a B300 the command runs too, without the compiled layer (it needs FlashAttention 3).

## What it builds on

Halo's own `build_packed_rows`, segment markers, one-document varlen helper and `AdamWBF16` deferred clip scale. @Droptops' [opt-hf entry](https://github.com/Droptops/halo/tree/fa9ef5eac90c31c2d958f076e59c2692f5b24df2) packs this row's offline GRPO batches the same way on H200 (published Dec 6). No packing code is reused from it. This change keeps the stock bf16 log-prob precision, refuses routed-expert models and families whose attention reads row positions, and ships isolation and float64 parity tests. Skipping recompute adapts @Droptops' [scoped uncheckpointing of decoder layers](https://github.com/Droptops/halo/blob/fa9ef5eac90c31c2d958f076e59c2692f5b24df2/halo/models/families/qwen3.py#L160-L227), rewritten on Halo's `gradient_checkpointing_plan` layer flags with a memory bound that ranks agree on. Giving a lone document its varlen set follows the same idea in their [final entry](https://github.com/Droptops/halo/tree/488d05adecf33802d794096445e46b13fb57cc41), using Halo's own helper. Taking FlashAttention 3 in place of Hopper's SDPA for these rows is also their idea (their final entry upgrades the default Hopper SDPA to FlashAttention-3 varlen inside a trainer-scoped context); ours asks the loader for its flash pick before the load, from the same gate that decides the packing. Freezing the GC heap is CPython's [`gc.freeze`](https://docs.python.org/3/library/gc.html#gc.freeze). Their entry reports 2.090× on one H200 (1.449 at batch 1, 3.015 at batch 8).

The single-process clip hand-off follows @mevlanayalcin's opt-hf branch, which had it first: [`_install_single_gpu_deferred_clip`](https://github.com/mevlanayalcin/halo/commit/1f7a4c89a36de34623c0ab15da23c9f8f28322fe) defers the clip into `AdamWBF16`'s fused step on one GPU, through the same Halo `defer_grad_scale` route and from the same branch of the mode setup as ours (commit dated Dec 6, public Dec 7; we read it on Dec 7 and pushed ours on Dec 9). The idea and its place in Halo are theirs. What we add: torch's own norm and coefficient, op for op, so the step is bitwise torch's clip then step; a fallback under a loss scaler; and the bitwise test.

## Limits

- Packing runs only on the full-logits offline GRPO path with a flash backend, for dense families whose document isolation Halo has measured, with no tensor, context or pipeline split; anything else keeps the padded path and logs why. Off Blackwell the script asks for FlashAttention 3 only where the run pins no attention.
- Recompute skipping needs the `HALO_` flag and engages only when the step fits with 15% headroom; it raises peak memory by the activations it keeps.
- The clip hand-off applies only to one process with `AdamWBF16`, a finite threshold and no loss scaler.
- bf16 runs are not bit-identical to the base (restarted positions, other GEMM shapes, and on Hopper another attention kernel and the compiled layer). The head's step-1 loss sits at 1% (batch 1) and 19% (batch 8) of the kit's band from its centre; at a batch whose base step-1 loss is near zero, which the stock kit cannot select on this row, rounding alone could exceed it.
- The compiled layer engages only for a dense `qwen3` on `flash_attention_3` (Hopper) and moves the end of step 1 from about 40 to 45 s after launch. In one probe on H200, liger-kernel 0.8.4's CuTe DSL rotary (which it picks for grad-carrying calls of at least 131,072 query head-rows, about 4,096 tokens on Qwen3-4B) gave losses 13.89 and 14.56 for a packed 8-document forward where per-document scoring, the Triton rotary under no_grad and transformers' native rotary agree on 13.28; we did not trace the cause. Base and head both take that kernel on such calls, so the compiled layer serves only calls under that size.

The full list of conditions and fallbacks is the manifest's `limitations`.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @JumbikTank, 2026-12-01
