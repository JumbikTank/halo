# Submission

*Modified by the team led by @JumbikTank for the Halo Competition.*

## Track

- Track: opt-meta
- Model: meta-models/Muse-Glimmer-30B
- Category (optimization tracks): async-rl
- Reference row (optimization tracks): muse-glimmer-30b-offline-grpo-fsdp2
- Best-use tracks: modal, lovable
- Team lead: @JumbikTank
- Branch of the public fork that holds the final code: opt/muse-offline-grpo

## What changed and why

Offline GRPO packs real tokens, isolates documents in attention and projects only scored positions. Each rank estimates whether it can retain activations. All ranks must agree to skip recomputation so their collectives stay aligned.

## Result

Rate: **3.25 → 7.36 samples/s/GPU (2.2670×)**. 8×B300, seed 42, 100 steps, seq 4k, batch 8, 2 interleaved repeats per side. [Kit record](experiments/muse-glimmer-30b-offline-grpo-fsdp2/result.json): `4a6c0a60` → `4d6ac14c`.

## How to reproduce

```bash
HALO_OFFLINE_GRPO_SKIP_RECOMPUTE=1 python scripts/benchmarks/reference/compare.py measure muse-glimmer-30b-offline-grpo-fsdp2 --point 4096x8
```

About 13 min for the command above, not the full comparison.

## What it builds on

[Droptops fa9ef5e](https://github.com/Droptops/halo/tree/fa9ef5eac90c31c2d958f076e59c2692f5b24df2) · [Droptops 488d05a](https://github.com/Droptops/halo/tree/488d05adecf33802d794096445e46b13fb57cc41)

## Limits

Peak memory rose from 94.7 to 208.9 GiB per GPU. The subsequent Hopper change is not part of this B300 result. BF16 losses differ from the base. [Method and attribution](https://huggingface.co/spaces/RealPepin/halo-padding-free/blob/main/muse-offline-grpo.md).

## Acknowledgment

- Rules read and accepted by: @JumbikTank, 2026-12-01
