# Submission

*Modified by the team led by @JumbikTank for the Halo Competition.*

## Track

- Track: opt-inkling
- Model: thinkingmachines/Inkling-2-Mini
- Category (optimization tracks): sft-step-time
- Reference row (optimization tracks): inkling2-mini-sft-lora-1gpu
- Best-use tracks: modal, lovable, white-circle, openrouter, firecrawl
- Team lead: @JumbikTank
- Branch of the public fork that holds the final code: opt/inkling-bulk-bake

## What changed and why

SFT compiles decoder layers but leaves routed experts eager. Compatible rows share a FlexAttention mask. On long single documents, FlashAttention handles distant keys and log-sum-exp merges both regions. The last layers retain activations when memory permits.

## Result

Geometric mean: **2,465.6 → 4,767.9 tokens/s/GPU (1.9337×)**. 1×H200, seed 42, 25 steps, 3 interleaved repeats per side. [Kit record](experiments/inkling2-mini-sft-lora-1gpu/result.json): `4a6c0a60` → `d915ba7f` (public counterpart `d775585f`, the same `halo/` tree).

- seq 1k, batch 1: 1,237.4 → 2,724.1
- seq 1k, largest batch that fits (16): 2,698.0 → 5,612.8
- seq 2k, batch 1: 2,254.6 → 4,694.5
- seq 2k, largest batch that fits (8): 2,860.1 → 5,320.6
- seq 4k, batch 1: 2,673.7 → 5,470.6
- seq 4k, largest batch that fits (5): 2,898.8 → 5,121.2
- seq 8k, batch 1: 2,742.4 → 5,053.8
- seq 8k, largest batch that fits (2): 2,816.6 → 4,929.0
- seq 16k, batch 1: 2,613.4 → 4,777.5
- seq 16k, largest batch that fits (1): 2,613.4 → 4,777.5
- seq 32k: neither side fit at batch 1; no larger batch fit.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure inkling2-mini-sft-lora-1gpu --point 4096x1
```

About 8 min for the command above, not the full comparison.

## What it builds on

[Rooster-Cogburn77 4e5b1d0](https://github.com/Rooster-Cogburn77/halo/tree/4e5b1d008345d1fefeb2a9fdf4f3fd9433deedd8) · [Pranav-Karra-3301 7522d24](https://github.com/Pranav-Karra-3301/halo/tree/7522d24760b0bfaebfa9f49bfff4aee9cecf0659) · [Microck 308f6e0](https://github.com/Microck/halo/tree/308f6e069e2b1cb62dedab6839dcd49ff47772d3) · [newjordan 5619bce](https://github.com/newjordan/halo/tree/5619bce0b2bc11cef9c661f683cb00f301e8782b) · [mevlanayalcin b0657e1](https://github.com/mevlanayalcin/halo/tree/b0657e12b1a8b6a326459293c2b21a2f42c96562) · [Droptops 23f5ead](https://github.com/Droptops/halo/tree/23f5ead16878a415bf1d943409753be933b0a1a5) · [czhou578 af2cb1b](https://github.com/czhou578/halo/tree/af2cb1b0df35361c0fbea7d3100af98d199caa08) · [mr-jones123 db4f4c2](https://github.com/mr-jones123/halo/tree/db4f4c22a11a6c440f08b4f9f58dd3914b208595) · [gigatoken 0.9.0](https://pypi.org/project/gigatoken/0.9.0/) · [TRL 1.14.2 BFD](https://github.com/huggingface/trl/blob/a01dc41fb1f09d56d8709c3ea2a2868f8c035560/trl/data_utils.py#L764-L851) · [josepha-mayo 3445394](https://github.com/josepha-mayo/halo/tree/34453943efa569e93cf8ce6976416f4ea20654c4) · [mevlanayalcin 8d9febc](https://github.com/mevlanayalcin/halo/tree/8d9febc00e0fc1798d6b15c61e45b313fecd8e46) · [raunak2007 a98ce7c](https://github.com/raunak2007/halo/tree/a98ce7c5c17ede100020d86964801bfd024fe7b6) · [avikj cc8934b](https://github.com/avikj/halo/tree/cc8934b39771a4d5095f3df9e92d07058b4e6625) · [alexgaoth 77e4a60](https://github.com/alexgaoth/halo/tree/77e4a6098a5ed917f7e7daf1c34974304d770ff7) · [raunak2007 4653751](https://github.com/raunak2007/halo/tree/46537510e46c3ef8de9d91098baf2bae9de67562) · [josepha-mayo a99625b](https://github.com/josepha-mayo/halo/tree/a99625b58a880958546e7bdaa6f3d3b37d337160) · [himanshu748 5b82ffe](https://github.com/himanshu748/halo/tree/5b82ffeb0a16b0bbebfa0771a4f4ca9362135e7d) · [himanshu748 527c897](https://github.com/himanshu748/halo/tree/527c897a87a7cfdc9775452a8e4f2d2d1cff8217) · [shiran-yu 69c394c](https://github.com/shiran-yu/halo/tree/69c394c66d1b34dadc95f5809af872f427cc8206)

## Limits

BF16 losses differ. The separate CPU result (25.1566×) excludes [later input checks](unicode_census.py) and does not count toward SFT. [Method and attribution](https://huggingface.co/spaces/RealPepin/halo-padding-free/blob/main/inkling-sft.md).

## Acknowledgment

- Rules read and accepted by: @JumbikTank, 2026-12-01
