# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: opt-inkling
- Model: thinkingmachines/Inkling-2-Mini (main row); thinkingmachines/Inkling-2-Small (second optimization)
- Category (optimization tracks): sft-step-time
- Reference row (optimization tracks): inkling2-mini-sft-lora-1gpu
- Best-use tracks: modal, lovable
- Team lead: @JumbikTank
- Branch of the public fork that holds the final code: opt/inkling-bulk-bake

## What changed and why

The base runs Inkling-2-Mini's decoder layers eager, their fp32 glue (norms, gates, short convolutions, residual reads) as many small kernels, over 48 layer calls a forward (24 layers, layers 6 to 17 looped three times); it calls FlexAttention once per batch row and recomputes every layer in backward under reentrant checkpointing. On CUDA, by default:

- **Compiled decoder layers.** Each decoder layer class's own forward runs under `torch.compile` (Inductor, deterministic mode, for that compile alone), one cache per class; the attention kernel and the routed experts run eager between the graphs. The short convolution traces as shifted products, the block and message residual reads become fused reductions, and the softcapped SwiGLU of the experts compiles on its own. `HALO_INKLING2_COMPILED_LAYERS=0` keeps the eager layers.
- **One FlexAttention call per batch.** Rows whose documents, window and padding match share one block mask and run in one kernel call.
- **FA3 for the far keys.** The relative bias reaches only 1,024 keys back. On Hopper, a full-attention layer whose rows are each one unpadded document of at least 2,048 tokens runs FlexAttention over the band with the bias and FlashAttention 3 over the keys further back, merged with the sink by log-sum-exp; the gradient is exact. `HALO_INKLING2_FAR_SPLIT=0` keeps one kernel call.
- **Trailing recompute budget.** In a single-process run, the last checkpointed layers run un-checkpointed while their activations fit, priced from the steps' own measured peaks under 90% of device memory, scaled by the step's allocated-to-reserved ratio; the tail is fixed after the warm-up steps. `HALO_INKLING2_RECOMPUTE_BUDGET=0` turns it off.

Every step trains the same rows and tokens with the same objective. Compiled numerics differ from eager by bf16 rounding; skipping recompute runs the same kernels on the same values.

## Result

On inkling2-mini-sft-lora-1gpu, on one H200 (Hugging Face Jobs), commit d915ba7f raised the rate from 2,465.6 to 4,767.9 tokens/s/GPU, a gain of 1.934× (+93.4%), the geometric mean over the 9 points both sides fit, 3 interleaved repeats per side. The kit's checks (finite_loss, batch_digests, order, data, step1_loss, loss_band, loss_mean) passed on every repeat. Per-point rates and peaks are in the manifest's `result` block, per-point speedups in the writeup.

Second optimization, unchanged from the previous entry: with `HALO_BULK_GIGATOKEN_BAKE=1`, the raw-text tokenize stage runs as one gigatoken call over tokenizer.json, checked in a tokenizers-only child; on inkling2-small-tokenization-cpu16 commit fab3a9e3 measured 4,392,927.5 → 110,511,156.8 text-tokens/s, 25.157×, with identical ids. Its own manifest fields and runs are in `notes`.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure inkling2-mini-sft-lora-1gpu --point 4096x1
```

One H200, about 8 minutes from empty caches (the 20.2 GB model download, the data build and a cold first launch of about 3 minutes); no environment variable (the levers are on by default on CUDA). The tokenization row: `HALO_BULK_GIGATOKEN_BAKE=1 python scripts/benchmarks/reference/compare.py measure inkling2-small-tokenization-cpu16`, 16 CPUs, about 2 minutes.

## What it builds on

PyTorch (`torch.compile`, Inductor, FlexAttention), FlashAttention 3's forward and backward ops, transformers' Inkling 2 model code. The far split follows @Rooster-Cogburn77's opt-inkling entry (local FlexAttention plus far FA3, merged by log-sum-exp); our implementation is our own. Batched FlexAttention and un-checkpointing in free memory appear first in @Pranav-Karra-3301, @Microck, @Rooster-Cogburn77, @czhou578, @newjordan, @mevlanayalcin and @Droptops' entries (in `builds_on`). Our scout read their diffs on Dec 10; the agents that wrote this code read only the scout's survey, not their code. The bake's credits are unchanged (gigatoken 0.9.0, TRL's BFD, and the entries listed in `builds_on`).

## Limits

- The compiled layers and the far split run on CUDA only; the far split needs Hopper with FA3, rows of one unpadded document each and at least 2,048 tokens. The recompute budget runs only in a single-process run and keys its tail on the exact token count; a new length starts fully checkpointed.
- The head compiles in its first step at each new shape (about 3 to 4 minutes cold on H200, about 1 minute from Inductor's cache); the kit's warm-up launch pays it for the first point, and each later point's first head repeat pays it again before the measured window (148–176 s to the first step in the reported run).
- The step-1 loss differs from the base by a fixed amount (+0.335% at 1k b1 in our probe); from step 2 the head's losses vary slightly between launches, within the kit's bands.
- The head keeps activations instead of recomputing them, so its peak memory at batch 1 is higher than the base's (1k b1 53.6/69.3; 2k b1 58.0/89.3; 4k b1 66.7/114.5; 8k b1 84.2/112.5 GiB; at 16k b1 and the largest batches the head peaks lower).
- 32k points: neither the base nor the head fits on H200; they are not counted.

The full list is the manifest's `limitations`.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @JumbikTank, 2026-12-01
