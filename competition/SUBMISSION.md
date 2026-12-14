# Submission

> Superseded on Dec 13 by `opt/mistral-offline-grpo`, the final entry of this track. This branch, `opt/mistral-bulk-bake`, stays public with `final_review: false` as the record of the earlier measurements.

*Modified by the team led by @JumbikTank for the Halo Competition.*

## Track

- Track: opt-mistral
- Model: mistralai/Mistral-Small-4-119B-2603
- Category (optimization tracks): tokenization
- Reference row (optimization tracks): mistral-small-4-tokenization-cpu16
- Best-use tracks: modal, lovable
- Team lead: @JumbikTank
- Branch of the public fork that holds the final code: opt/mistral-offline-grpo

## What changed and why

The raw-text loader decodes Parquet pages while building the encoder. One gigatoken call replaces per-document calls. A separate process checks tokenizer settings and sampled IDs. Incompatible inputs revert to the standard path.

## Result

Rate: **3,647,239.9 → 131,119,046.8 text-tokens/s (35.9502×)**. 16 pinned CPUs, cold launches, whole sample, 3 interleaved repeats per side. [Kit record](experiments/mistral-small-4-tokenization-cpu16/result.json): `4a6c0a60` → `1e894efa`.

## How to reproduce

```bash
HALO_BULK_GIGATOKEN_BAKE=1 python scripts/benchmarks/reference/compare.py measure mistral-small-4-tokenization-cpu16
```

About 3 min for the command above, not the full comparison.

## What it builds on

[gigatoken 0.9.0](https://pypi.org/project/gigatoken/0.9.0/) · [TRL 1.14.2 BFD](https://github.com/huggingface/trl/blob/a01dc41fb1f09d56d8709c3ea2a2868f8c035560/trl/data_utils.py#L764-L851) · [josepha-mayo 3445394](https://github.com/josepha-mayo/halo/tree/34453943efa569e93cf8ce6976416f4ea20654c4) · [mevlanayalcin 8d9febc](https://github.com/mevlanayalcin/halo/tree/8d9febc00e0fc1798d6b15c61e45b313fecd8e46) · [raunak2007 a98ce7c](https://github.com/raunak2007/halo/tree/a98ce7c5c17ede100020d86964801bfd024fe7b6) · [avikj cc8934b](https://github.com/avikj/halo/tree/cc8934b39771a4d5095f3df9e92d07058b4e6625) · [alexgaoth 77e4a60](https://github.com/alexgaoth/halo/tree/77e4a6098a5ed917f7e7daf1c34974304d770ff7) · [raunak2007 4653751](https://github.com/raunak2007/halo/tree/46537510e46c3ef8de9d91098baf2bae9de67562) · [josepha-mayo a99625b](https://github.com/josepha-mayo/halo/tree/a99625b58a880958546e7bdaa6f3d3b37d337160) · [himanshu748 5b82ffe](https://github.com/himanshu748/halo/tree/5b82ffeb0a16b0bbebfa0771a4f4ca9362135e7d) · [himanshu748 527c897](https://github.com/himanshu748/halo/tree/527c897a87a7cfdc9775452a8e4f2d2d1cff8217) · [shiran-yu 69c394c](https://github.com/shiran-yu/halo/tree/69c394c66d1b34dadc95f5809af872f427cc8206) · [raunak2007 7e8069d](https://github.com/raunak2007/halo/tree/7e8069d6e57643e48f1d0d28446cb5d9d8a0864e)

## Limits

The whole launch took 56.0 → 34.2 s. Batch digests matched. Outside this sample, `ʕˠჀa` exposed a split error. [Check the sample and counterexample](unicode_census.py). The timing predates the Unicode, split-reuse, EOS and Arrow fixes. [Method and attribution](https://huggingface.co/spaces/RealPepin/halo-padding-free/blob/main/mistral-bulk-bake.md).

## Acknowledgment

- Rules read and accepted by: @JumbikTank, 2026-12-01
