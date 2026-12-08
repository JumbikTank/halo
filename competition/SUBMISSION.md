# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: opt-inkling
- Model: thinkingmachines/Inkling-2-Small
- Category (optimization tracks): tokenization
- Reference row (optimization tracks): inkling2-small-tokenization-cpu16
- Best-use tracks: modal, lovable
- Team lead: @JumbikTank
- Branch of the public fork that holds the final code: opt/inkling-bulk-bake

## What changed and why

The stock raw-text bake tokenizes one document per call in 16 map workers, rebuilds the tokenizer in each, writes Python lists of ids through Arrow, runs a second pass to filter the rejected rows and, for a packed bake, packs each block of rows with TRL's BFD in the workers. With `HALO_BULK_GIGATOKEN_BAKE=1`, `halo/data/preprocessed/bulk_text_bake.py` replaces that with one in-process path; the tokenization row times `load_input_dataset` and `tokenize_dataset` directly, so it exercises the in-memory read (without the thread, which only `prepare_dataset.py` starts), the one-call encode and the numpy close, and neither the pack nor the write:

- The encoder is built once, inside the clock, from the live fast tokenizer's `backend_tokenizer.to_str()` (truncation and padding cleared as transformers clears them) by gigatoken 0.9.0, and encodes the whole split in one call on its thread pool, reading the Arrow text buffers without a copy.
- Rows the stock filter drops (None or empty text) are dropped, EOS is appended and unpacked rows are cut in numpy, at the stock writer's widths (int32 ids, int8 mask).
- `bfd` packing is an exact replica of TRL's `_pack_bfd(on_seq_length_overflow="truncate")` over the same row blocks, formed after the filter, then one gather; Halo's own writer and metadata stamp the artifact.
- A small local parquet input is read into memory without a `datasets` cache, on a thread that overlaps the model config and tokenizer loads in `prepare_dataset.py`.

Before the bulk encode, transformers' own call encodes a spot check (the backend probes, every added token in context, 16 of the split's documents and the longest one up to a size bound), and any difference raises. A gate keeps the stock path, with a WARNING, for configurations the bulk path does not replicate; without the variable nothing changes.

## Result

On the inkling2-small-tokenization-cpu16 row, with a B300 attached and 16 pinned CPUs, the rate rose from 4,779,553.6 to 34,981,066.5 text-tokens/s, a gain of 7.3189× (+631.89%), outside noise. The run used 3 interleaved repeats per side and one discarded warm-up launch per side. inputs, batch_digests, cold_launches and whole_launch passed on every repeat: every output row's ids match the base bit for bit.

## How to reproduce

```bash
HALO_BULK_GIGATOKEN_BAKE=1 python scripts/benchmarks/reference/compare.py measure inkling2-small-tokenization-cpu16
```

CPU-only work on 16 pinned CPUs; about 2 minutes from an empty scratch root and HF cache, the tokenizer download and sample build included.

## What it builds on

gigatoken 0.9.0 ([PyPI](https://pypi.org/project/gigatoken/0.9.0/)), the stock wheel in the Halo image, as the encoder library; Halo already ships it as an optional per-row tokenizer backend, and this entry uses it in one in-process bulk call. [TRL](https://github.com/huggingface/trl)'s `_pack_bfd(on_seq_length_overflow="truncate")`, whose behaviour the in-memory BFD replicates and is tested against. Halo's own writer, metadata stamp and rejected-row report.

Before designing this entry we studied josepha-mayo's gigatoken-based entries: their Qwen CPU16 data-processing entry and their Nemotron tokenization entry (https://github.com/josepha-mayo/halo/tree/34453943efa569e93cf8ce6976416f4ea20654c4), which runs a patched gigatoken build through its own Rust loader. No code from them is used: this entry calls the stock gigatoken 0.9.0 wheel once, in process, inside Halo's data path, and packs with an exact TRL-style BFD.

## Limits

Opt-in: without HALO_BULK_GIGATOKEN_BAKE=1 every bake takes the stock per-row path. With it, the bulk path runs only for a raw-text bake (not VLM), unpacked or packed bfd, with no completion-only labels, no reasoning-effort column, no pad/eos/bos/chat-template override, a fast byte-level or byte-fallback BPE tokenizer using transformers' own call with split_special_tokens off, a string text column on an unindexed split under 4 GiB, and one rank; any other split falls back to the stock path with a WARNING naming the variable and the reason. It holds the split's ids in memory; the in-memory parquet read is bounded by the file's decoded size against the same 4 GiB. Exactness is shown on the pinned 100,000 rows for the Inkling 2 and Nemotron 3.5 tokenizers and by tests; each run spot-checks the backend probes, every added token in context, 16 documents up to 32 KiB and the longest one up to 256 KiB against transformers' own call. Documents outside that check are not compared, so it is not a proof for every input.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @JumbikTank, 2026-12-01
