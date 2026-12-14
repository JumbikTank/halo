# Submission

*Modified by the team led by @JumbikTank for the Halo Competition.*

## Track

- Track: opt-hf
- Model: Qwen/Qwen3-4B-Instruct-2507
- Category (optimization tracks): other
- Reference row (optimization tracks): qwen3-4b-offline-grpo-1gpu
- Best-use tracks: modal, lovable, white-circle, openrouter, firecrawl
- Team lead: @JumbikTank
- Branch of the public fork that holds the final code: opt/qwen-offline-grpo

## What changed and why

The offline trainer packs real tokens and projects only scored positions. An activation budget decides when to skip recomputation. On Hopper an uncheckpointed Qwen3 decoder runs as a compiled layer around FlashAttention, and the optimizer consumes the clip coefficient during its update.

## Result

**6.98 → 19.3 samples/s/GPU (2.7697×)**. 1×H200, seed 42, 100 steps, 3 interleaved repeats per side. [Kit result](experiments/qwen3-4b-offline-grpo-1gpu/result.json) · [report](experiments/qwen3-4b-offline-grpo-1gpu/report.txt).

- seq 6k, batch 1: 4.34 → 9.74
- seq 6k, batch 8: 11.2 → 38.4

## How to reproduce

```bash
HALO_OFFLINE_GRPO_SKIP_RECOMPUTE=1 python scripts/benchmarks/reference/compare.py measure qwen3-4b-offline-grpo-1gpu --point 6144x8
```

About 3 minutes for the head command.

## What it builds on

[Droptops: selective checkpointing](https://github.com/Droptops/halo/tree/fa9ef5eac90c31c2d958f076e59c2692f5b24df2) · [Droptops: FA3 and single-document boundaries](https://github.com/Droptops/halo/tree/488d05adecf33802d794096445e46b13fb57cc41) · [mevlanayalcin: clip hand-off](https://github.com/mevlanayalcin/halo/commit/1f7a4c89a36de34623c0ab15da23c9f8f28322fe) · [irajmoradi: gc.freeze](https://github.com/irajmoradi/halo/commit/ae8f2b5980c0b928b0322a1a66bb3200b18b9fd4) · [AMD MLPerf Training 6.1](https://rocm.blogs.amd.com/artificial-intelligence/mlperf-training-v6.1/README.html) · [modded-nanogpt PR 344](https://github.com/KellerJordan/modded-nanogpt/pull/344)

## Limits

Peak memory increased at batch 8. The compiled path requires unsharded Qwen3, FA3 and inactive checkpointing. With deferred clipping, optimizer callbacks see unclipped gradients. The checkpoint fix was in the timed tree. Later edits affect notices, documentation and a CPU test fixture. [Method and controls](https://huggingface.co/spaces/RealPepin/halo-padding-free/blob/main/qwen-offline-grpo.md).

## Acknowledgment

- Rules read and accepted by: @JumbikTank, 2026-12-01
