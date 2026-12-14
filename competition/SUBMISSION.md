# Submission

*Modified by the team led by @JumbikTank for the Halo Competition.*

## Track

- Track: opt-nemotron
- Model: nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16
- Category (optimization tracks): async-rl
- Reference row (optimization tracks): nemotron-3.5-lightning-offline-grpo-ep8
- Best-use tracks: modal, lovable, white-circle, openrouter, firecrawl
- Team lead: @JumbikTank
- Branch of the public fork that holds the final code: opt/nemotron-offline-grpo

## What changed and why

Offline GRPO packs the rank’s rows into one forward. Both the convolution and the Mamba scan restart at document boundaries. A guarded Triton backend computes the scalar-gated FLA backward on Hopper. The trainer measures activation cost before choosing which layers can safely retain their activations.

## Result

**5.0 → 18.8 samples/s/GPU (3.7525×)**. 8×H200, seed 42, 100 steps, 3 interleaved repeats per side. [Kit result](experiments/nemotron-3.5-lightning-offline-grpo-ep8/result.json) · [report](experiments/nemotron-3.5-lightning-offline-grpo-ep8/report.txt).

- seq 6k, batch 8: 5.0 → 18.8

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure nemotron-3.5-lightning-offline-grpo-ep8 --point 6144x8
```

About 14 minutes for the head command.

## What it builds on

[Droptops: offline packing](https://github.com/Droptops/halo/tree/fa9ef5eac90c31c2d958f076e59c2692f5b24df2) · [Droptops: Hopper FA3](https://github.com/Droptops/halo/tree/488d05adecf33802d794096445e46b13fb57cc41) · [Droptops: segmented Mamba](https://github.com/Droptops/halo/tree/2bc384430f03e530a1c4c8e047477365a9809b3f) · [Droptops: scalar-gated derivative](https://github.com/Droptops/halo/tree/b836a8e517def39d701e4bad19ccab7738eb7a68) · [solumos: EP reserve and terminal skip](https://github.com/solumos/halo/tree/cc42248d627152444a484ddd8d44ee8c0ae2875a) · [FLA: chunked scan](https://github.com/fla-org/flash-linear-attention/tree/413ad2c655ece57b94bc9ddc51fdbd43cf09d984) · [irajmoradi: gc.freeze](https://github.com/irajmoradi/halo/commit/ae8f2b5980c0b928b0322a1a66bb3200b18b9fd4)

## Limits

Keeping activations increases peak memory. The router reserve is empirical, not a worst-case bound. The stateless mixer also serves training outside GRPO; those rows were not benchmarked. No H100 result is implied. Removed unrelated CPU preprocessing code; the resulting tree was not part of the paired comparison. [Method and controls](https://huggingface.co/spaces/RealPepin/halo-padding-free/blob/main/nemotron-offline-grpo.md).

## Acknowledgment

- Rules read and accepted by: @JumbikTank, 2026-12-01
