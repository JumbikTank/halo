# Submission

*Modified by the team led by @JumbikTank for the Halo Competition.*

## Track

- Track: opt-gpt-oss
- Model: unsloth/gpt-oss-20b-BF16
- Category (optimization tracks): other
- Reference row (optimization tracks): gpt-oss-20b-reward-ep8
- Best-use tracks: modal, lovable, white-circle, openrouter, firecrawl
- Team lead: @JumbikTank
- Branch of the public fork that holds the final code: opt/gptoss-reward-padding

## What changed and why

Deleting pads changes expert counts. Transformers strips masked queries before FA4 and restores zeros before projection. Identical pads take the same routes. We compute one pad’s expert output per rank and count every route. Peak memory fell from 101.5 to 67.3 GiB per GPU.

## Result

Rate: **9,268.0 → 16,745.6 tokens/s/GPU (1.8068×)**. 8×B300, seed 42, 100 steps, seq 4k, batch 4, 3 interleaved repeats per side. [Kit record](experiments/gpt-oss-20b-reward-ep8/result.json): `4a6c0a60` → `362f4f63`.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure gpt-oss-20b-reward-ep8 --point 4096x4
```

About 8 min for the command above, not the full comparison.

## What it builds on

No third-party implementation reused. Design precedents: [josepha-mayo d6b60c3](https://github.com/josepha-mayo/halo/tree/d6b60c3f2821f8de728f36aba12b75a46a338a15) · [AMD MLPerf Training 6.1](https://rocm.blogs.amd.com/artificial-intelligence/mlperf-training-v6.1/README.html)

## Limits

Both revisions neutralized and froze attention sinks. Requires grouped experts and native balancing. Empty sequences keep all positions. First-step losses matched; later losses differed. On steps 6–100, `<|im_end|>` appears in 2,800 of 3,040 rejected sequences and no chosen ones. Of the 240 pairs without it, at least 240 scored higher for the chosen sequence in all six training runs, conditional on the [logged-loss bound](reward_check.py). [Method and attribution](https://huggingface.co/spaces/RealPepin/halo-padding-free/blob/main/gpt-oss-reward.md).

## Acknowledgment

- Rules read and accepted by: @JumbikTank, 2026-12-01
