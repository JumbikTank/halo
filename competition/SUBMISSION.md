# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: opt-hf
- Model: Qwen/Qwen3-4B-Instruct-2507
- Category (optimization tracks): other
- Reference row (optimization tracks): qwen3-4b-offline-grpo-1gpu
- Best-use tracks: modal
- Team lead: @JumbikTank
- Branch of the public fork that holds the final code: opt/qwen-offline-grpo

## What changed and why

Offline GRPO batches are padded twice: prompts on the left, completions on the right. On the full-logits path every linear layer, MLP and the vocabulary projection ran over that padding. `OfflineGRPOTrainer` now flattens each training batch into one row of real tokens with Halo's own `build_packed_rows`. Positions restart for each row, and the FlashAttention varlen boundaries are passed explicitly instead of being inferred. The vocabulary projection runs only at scored positions, and log-probs return to the stock batch-by-completion layout, so the loss code is unchanged. Under RoPE attention depends only on token distance, so restarting positions at 0 changes only rounding. A gate, `padded_rows_refusal`, keeps the stock path wherever packing could change the step: non-flash backends, families whose attention reads row positions or whose isolation Halo has not measured, MoE balancing, and tensor, context or pipeline splits.

Both points of this row are also bound by the host: a 4B model on one B300 waits on kernel launches, and the row's config recomputes every decoder layer in backward. Three smaller changes cut that host work without changing the step:

- `HALO_OFFLINE_GRPO_SKIP_RECOMPUTE=1` turns the decoder layers' checkpointing off for one forward and backward when the micro-batch's activations fit in device memory with 15% headroom, and restores it after. The bound uses the padded token count, so it needs no host sync; ranks agree on the decision. The flag is refused with the checkpointing plan and skipped for routed-expert models and pipeline runs. With deterministic kernels the loss and every gradient are `torch.equal` to the recomputing run.
- Qwen3 dense norms, `q_norm` and `k_norm` included, run on torch's fused `F.rms_norm`, as Halo's own Qwen3 MoE spec already does, instead of Liger's kernel.
- Offline GRPO collects and freezes the GC heap at train start and unfreezes it at the end, so a full collection no longer scans the model's Python objects mid-run.

## Result

On one B300 at 6,144 tokens, batch 1 rose from 8.13 to 13.8 samples/s/GPU (1.704×) and batch 8 from 32.0 to 59.4 (1.857×), a row gain of 1.779× (+77.9%), both points outside noise. The run used 3 interleaved repeats per side, 100 steps and seed 42. finite_loss, batch_digests, step1_loss and loss_mean passed on every repeat. Peak allocated memory is 31.4 GiB at batch 1 on both sides and 49.9 GiB at batch 8 on the head (31.4 on the base): the head keeps the activations it no longer recomputes.

A float64 CPU test (`tests/cpu/trainers/test_offline_grpo_padding_free.py`) runs the stock padded path at its real left-shifted positions against the packed path, on tiny Qwen3 and Muse Glimmer models. Completion log-probs and every gradient of the DAPO loss match. Changing one row leaves every other row's log-probs bit-identical, on CPU and on one B300 with FA4. `tests/cpu/trainers/test_offline_grpo_skip_recompute.py` checks that skipping recompute leaves log-probs, loss and every gradient `torch.equal` under reentrant and non-reentrant checkpointing, that a step that does not fit still recomputes, and that two ranks take the same decision.

## How to reproduce

```bash
HALO_OFFLINE_GRPO_SKIP_RECOMPUTE=1 python scripts/benchmarks/reference/compare.py measure qwen3-4b-offline-grpo-1gpu --point 6144x8
```

One B300; about 3 minutes from an empty scratch root and HF cache, the model download and data build included.

## What it builds on

Halo's own `build_packed_rows` and segment markers. @Droptops' [opt-hf entry](https://github.com/Droptops/halo/tree/fa9ef5eac90c31c2d958f076e59c2692f5b24df2) packs this row's offline GRPO batches the same way on H200 (published Dec 6). No code is reused from it. This change differs in three ways: it keeps the stock bf16 log-prob precision, it refuses MoE balancing and families whose attention reads row positions, and it ships isolation and float64 parity tests.

Skipping recompute adapts @Droptops' [scoped uncheckpointing of decoder layers](https://github.com/Droptops/halo/blob/fa9ef5eac90c31c2d958f076e59c2692f5b24df2/halo/models/families/qwen3.py#L160-L227) in the same entry, rewritten on Halo's `gradient_checkpointing_plan` layer flags with a memory bound that ranks agree on. Native `rms_norm` for Qwen3 dense copies Halo's own Qwen3 MoE spec; @Droptops also ran native `rms_norm` on this row. Freezing the GC heap is CPython's [`gc.freeze`](https://docs.python.org/3/library/gc.html#gc.freeze).

## Limits

Packing is enabled only on the full-logits offline GRPO path with FlashAttention 2/3/4, for families whose document isolation Halo has measured and whose attention does not read row positions, with no MoE balancing and no tensor, context or pipeline split. Recompute skipping needs the HALO_ flag, refuses routed-expert models, pipeline runs and the checkpointing plan, and engages only when the step fits with 15% headroom; it raises peak memory by the activations it keeps. bf16 runs are not bit-identical to the base: the packed row restarts positions at 0 and runs other GEMM shapes, and the Qwen3 norms use torch's fused `rms_norm` instead of Liger's.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @JumbikTank, 2026-12-01
