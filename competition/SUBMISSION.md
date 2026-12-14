# Submission

> Superseded on Dec 13 by `opt/nemotron-offline-grpo`, the final entry of this track. This branch, `opt/nemotron-bulk-bake`, stays public with `final_review: false` as the record of the earlier measurements.

*Modified by the team led by @JumbikTank for the Halo Competition.*

## Track

- Track: opt-nemotron
- Model: nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16
- Category (optimization tracks): async-rl
- Reference row (optimization tracks): nemotron-3.5-lightning-offline-grpo-ep8
- Best-use tracks: modal, lovable
- Team lead: @JumbikTank
- Branch of the public fork that holds the final code: opt/nemotron-offline-grpo

## What changed and why

The offline GRPO scorer packs each rank’s rows. FlashAttention and a chunked Mamba scan respect document boundaries. The trainer retains padding when balancing needs padded routes. Peak memory fell from 44.1 to 36.9 GiB per GPU.

## Result

Rate: **4.99 → 11.7 samples/s/GPU (2.3357×)**. 8×H200, seed 42, 100 steps, seq 6k, batch 8, 3 interleaved repeats per side. [Kit record](experiments/nemotron-3.5-lightning-offline-grpo-ep8/result.json): `4a6c0a60` → `986a0629`.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure nemotron-3.5-lightning-offline-grpo-ep8 --point 6144x8
```

About 8 min for the command above, not the full comparison.

## What it builds on

[Droptops fa9ef5e](https://github.com/Droptops/halo/tree/fa9ef5eac90c31c2d958f076e59c2692f5b24df2) · [Droptops 488d05a](https://github.com/Droptops/halo/tree/488d05adecf33802d794096445e46b13fb57cc41) · [Droptops 2bc3844](https://github.com/Droptops/halo/tree/2bc384430f03e530a1c4c8e047477365a9809b3f) · [gigatoken 0.9.0](https://pypi.org/project/gigatoken/0.9.0/) · [TRL 1.14.2 BFD](https://github.com/huggingface/trl/blob/a01dc41fb1f09d56d8709c3ea2a2868f8c035560/trl/data_utils.py#L764-L851) · [josepha-mayo 3445394](https://github.com/josepha-mayo/halo/tree/34453943efa569e93cf8ce6976416f4ea20654c4) · [mevlanayalcin 8d9febc](https://github.com/mevlanayalcin/halo/tree/8d9febc00e0fc1798d6b15c61e45b313fecd8e46) · [raunak2007 a98ce7c](https://github.com/raunak2007/halo/tree/a98ce7c5c17ede100020d86964801bfd024fe7b6) · [avikj cc8934b](https://github.com/avikj/halo/tree/cc8934b39771a4d5095f3df9e92d07058b4e6625) · [alexgaoth 77e4a60](https://github.com/alexgaoth/halo/tree/77e4a6098a5ed917f7e7daf1c34974304d770ff7)

## Limits

EP setup disabled the recomputation shortcut. We later removed it and added a Blackwell autotuning guard. CPU preparation (11.2632×) predates [Unicode checks](unicode_census.py) and is separate from GRPO. We did not retime the final revision. [Method and attribution](https://huggingface.co/spaces/RealPepin/halo-padding-free/blob/main/nemotron-bulk-bake.md).

## Acknowledgment

- Rules read and accepted by: @JumbikTank, 2026-12-01
