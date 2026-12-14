# Submission

*Modified by the team led by @JumbikTank for the Halo Competition.*

## Track

- Track: opt-gemma
- Model: google/gemma-4-26B-A4B-it
- Category (optimization tracks): other
- Reference row (optimization tracks): gemma4-26b-a4b-reward-ep8
- Best-use tracks: modal, lovable, white-circle, openrouter, firecrawl
- Team lead: @JumbikTank
- Branch of the public fork that holds the final code: opt/gemma-reward-padding-free

## What changed and why

The reward trainer flattens right-padded preference pairs. Sliding attention masks document boundaries; global attention runs per document. Pooling still selects each sequence’s last real token. Peak memory fell from 198.0 to 104.4 GiB per GPU.

## Result

Rate: **4,549.0 → 9,698.1 tokens/s/GPU (2.1319×)**. 8×B300, seed 42, 100 steps, seq 4k, batch 4, 3 interleaved repeats per side. [Kit record](experiments/gemma4-26b-a4b-reward-ep8/result.json): `4a6c0a60` → `ef4f62cb`.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure gemma4-26b-a4b-reward-ep8 --point 4096x4
```

About 9 min for the command above, not the full comparison.

## What it builds on

No third-party implementation reused. Design precedent: [josepha-mayo d6b60c3](https://github.com/josepha-mayo/halo/tree/d6b60c3f2821f8de728f36aba12b75a46a338a15)

## Limits

BF16 first-step loss changed from 1.512 to 1.462 and gradient norm from 943.0 to 1,545.6. The kit checked finite loss, not equality. In a separate two-pair probe, sampled BF16 gradients had cosine −0.198. We did not measure held-out reward accuracy. On steps 6–100, `<|im_end|>` appears in 2,801 of 3,040 rejected sequences and no chosen ones. Of the 239 pairs without it, at least 227 scored higher for the chosen sequence in all six training runs, conditional on the [logged-loss bound](reward_check.py). [Method and attribution](https://huggingface.co/spaces/RealPepin/halo-padding-free/blob/main/gemma-reward.md).

## Acknowledgment

- Rules read and accepted by: @JumbikTank, 2026-12-01
