# Faster packed raw-text preparation for Qwen3-4B

## Track

- Track: opt-hf
- Model: Qwen/Qwen3-4B-Instruct-2507
- Category (optimization tracks): data-processing
- Reference row (optimization tracks): qwen3-4b-data-processing-cpu16
- Best-use track: Modal
- Team lead: @JumbikTank
- Submission branch: `submit/opt-hf-qwen-100k` on `JumbikTank/halo`.

## What changed and why

Halo built a token-length mask for each raw-text document, decoded it while filtering and then discarded it before packing. We store one keep bit per document instead. Mixed selections read the Boolean column rather than token lists; a split with no rejected documents needs no identity index. Kept document order and duplicates are preserved.

Best-fit decreasing (BFD) discards the suffix of a document that would fill a packed row. For compatible stock tokenizers, Halo uses [Hugging Face’s encoder without character offsets](https://github.com/huggingface/tokenizers/blob/7f1623b90b5adfb9bc327d4c3468d2f70bbce262/tokenizers/src/tokenizer/mod.rs#L1349-L1368) and its [existing early exit](https://github.com/huggingface/tokenizers/pull/1990) to return just the prefix the packer needs. EOS is kept only if it fits. Other packers, standalone tokenization and chat are not shortened. Neither the reference kit nor the packer changed.

## Result

On the pinned 100,000-document FineWeb-Edu sample, the official kit measured **3,424.8 → 4,705.7 input documents/s (+37.40%)** against `db5cca3f2`, above its 1% noise margin. The complete launch fell from 46.9 to 39.2 s (medians). Three scored pairs and one discarded warm-up per side, same host. Across all eight launches each of the 87 ordered digest blocks matched: 22,199 packed rows and 90,590,358 tokens.

[Unmodified reference report](artifacts/qwen-packed-text/f28b3c90/reference.txt) · [unmodified result JSON](artifacts/qwen-packed-text/f28b3c90/result.json) · [selected fields from all eight launches](artifacts/qwen-packed-text/f28b3c90/launch-evidence.json) · [measured revisions, checksums and omitted metadata](artifacts/qwen-packed-text/f28b3c90/evidence-checksums.json). The per-launch companion contains no raw logs or environment dump.

[Writeup and evidence packaged for the static Hugging Face Space](writeup-qwen/README.md).

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure qwen3-4b-data-processing-cpu16
```

Run on the base and candidate in the Halo 1.3.0 Hopper image with 16 CPUs. To reproduce the interleaved comparison, use `compare.py run qwen3-4b-data-processing-cpu16 --base db5cca3f2f529557a50dc9c76d116469dfbbdb32 --repeats 3` through Python from the candidate checkout. The kit staged the same immutable sample/tokenizer before the clocks and used fresh per-launch artifact and cache directories. A separate attempt to time the standalone command with downloads lost its report in transit. Neither cold timing is verified.

## Limits

This is a CPU preparation result on an H100 host, not GPU training performance or a leaderboard placement. The comparison measures the changes together; it does not isolate them or establish an incremental gain over an earlier release.

## Platforms used

[Modal](https://modal.com/) ran the scored comparison on one fresh host: NVIDIA H100 80GB HBM3, 16 CPU workers, 48 GiB RAM requested. The comparison took 441.7 seconds; posted usage was $0.68736769. The separate H100 cold-check app used $0.83098834 and contributed no measurement to that result.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @JumbikTank, 2026-12-01
