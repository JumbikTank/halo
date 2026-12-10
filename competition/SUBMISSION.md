# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: opt-mistral
- Model: mistralai/Mistral-Small-4-119B-2603
- Category (optimization tracks): tokenization
- Reference row (optimization tracks): mistral-small-4-tokenization-cpu16
- Best-use tracks: modal, lovable
- Team lead: @JumbikTank
- Branch of the public fork that holds the final code: opt/mistral-bulk-bake

## What changed and why

The stock raw-text bake tokenizes one document per call in 16 map workers, rebuilds the tokenizer in each, writes Python lists of ids through Arrow, runs a second pass to filter the rejected rows and, for a packed bake, packs each block of rows with TRL's BFD in the workers. With `HALO_BULK_GIGATOKEN_BAKE=1`, `halo/data/preprocessed/bulk_text_bake.py` replaces that with one in-process path; the tokenization row times `load_input_dataset` and `tokenize_dataset` directly, so it exercises the tokenizer check, the sample read, the one-call encode and the numpy close, and neither the pack nor the write:

- **tokenizer.json checked in a tokenizers-only child while gigatoken encodes.** `load_tokenizer` starts a child process (`python tokenizer_file_check.py`, importing the tokenizers library alone) that loads the model's tokenizer.json and encodes the spot check, and reads the directory's tokenizer_config.json, special_tokens_map.json and config.json to confirm transformers would load the tokenizer as that file alone. Meanwhile the parent builds gigatoken 0.9.0's encoder from the same file and encodes the whole split in one call on its thread pool. The parent's ids stand only when the file checks pass and gigatoken matches the child's ids on every probe; a file check that refuses, or no report within 120 s, loads the tokenizer through transformers as before, and a spot-check difference takes the per-row path. No transformers load is left in the clock on this row.
- **glibc heap padding.** Until the report, the parent's glibc heap grows 256 MiB at a time and is trimmed only past 1 GiB free (Linux, glibc only), and the child gets the same through glibc's environment variables, so gigatoken's and tokenizers' many grow-and-free cycles stop faulting pages in again.
- **Parquet read in page windows, under the encoder build.** The local sample's large string column is cut into windows of whole pages, each decoded by pyarrow's own reader on its own thread; a layout it does not recognize is read by `pq.read_table`. No `datasets` cache is written. gigatoken's build of the encoder holds the GIL and pyarrow's reader does not, so the read starts one round of windows on all CPUs but two and, once every window has entered the reader, builds the encoder (from tokenizer.json's bytes) while they decode. This happens in the kit's call order and in `prepare_dataset.py`'s own bake alike.
- **One buffer, closed in numpy.** The text column's chunks are joined in parallel into one buffer, without cast, combine or fill-null copies; rows the stock filter drops (None or empty text) are dropped, EOS is appended and unpacked rows are cut in numpy, at the stock writer's widths (int32 ids, int8 mask).
- `bfd` packing is an exact replica of TRL's `_pack_bfd(on_seq_length_overflow="truncate")` over the same row blocks, formed after the filter, then one gather; Halo's own writer and metadata stamp the artifact.

The spot check covers the backend probes, every added token in context, 16 of the split's documents, the longest one up to a size bound and every document holding a code point RE2's Unicode tables leave unassigned (Unicode 16/17 letters and marks, where gigatoken and tokenizers can disagree). A gate keeps the stock per-row path, with a WARNING, for configurations the bulk path does not replicate, for a tokenizer gigatoken cannot load and for any spot-check difference; without the variable nothing changes.

## Result

On the mistral-small-4-tokenization-cpu16 row, on a Modal CPU-only container (no GPU) with 16 pinned CPUs, commit 1e894efa raised the rate from 3,647,239.9 to 131,119,046.8 text-tokens/s, a gain of 35.950× (+3495.02%), outside noise. The run used 3 interleaved repeats per side and one discarded warm-up launch per side. The kit's checks (inputs, batch_digests, cold_launches, whole_launch) passed on every repeat: every output row's ids match the base bit for bit. Earlier runs (fab3a9e3, 5c71cf47, 7458e9cd, a4409927, 7346da59) and the a4409927 sweep over all 16 CPU rows are listed in the manifest's `notes`, each with its own directory.

## How to reproduce

```bash
HALO_BULK_GIGATOKEN_BAKE=1 python scripts/benchmarks/reference/compare.py measure mistral-small-4-tokenization-cpu16
```

CPU-only work on 16 pinned CPUs; about 3 minutes from an empty scratch root and HF cache, the tokenizer download and sample build included.

## What it builds on

gigatoken 0.9.0 ([PyPI](https://pypi.org/project/gigatoken/0.9.0/)), the stock wheel in the Halo image, as the encoder library; Halo already ships it as an optional per-row tokenizer backend, and this entry uses it in one in-process bulk call. [TRL](https://github.com/huggingface/trl)'s `_pack_bfd(on_seq_length_overflow="truncate")`, whose behaviour the in-memory BFD replicates and is tested against. Halo's own writer, metadata stamp and rejected-row report.

Before designing this entry we studied josepha-mayo's gigatoken-based entries: their Qwen CPU16 data-processing entry and their Nemotron tokenization entry (https://github.com/josepha-mayo/halo/tree/34453943efa569e93cf8ce6976416f4ea20654c4), which runs a patched gigatoken build through its own Rust loader. No code from them is used: this entry calls the stock gigatoken 0.9.0 wheel once, in process, inside Halo's data path, and packs with an exact TRL-style BFD.

@mevlanayalcin's opt-hf branch (https://github.com/mevlanayalcin/halo/tree/8d9febc00e0fc1798d6b15c61e45b313fecd8e46, listed in `builds_on`) is earlier work on the same idea: its commit 8bd75c0b passes Arrow text to gigatoken's `encode_batch`, packs with an exact BFD in C and reads the Parquet file directly. Our lead read that branch's writeup and manifest the day before this entry was designed; our logs show no session opening its tokenization code (`fast_prep_engine.py`, 8bd75c0b) before Dec 9.

Code our research read before this bake was designed, sharing a lever with it, is credited in `builds_on`: raunak2007 (https://github.com/raunak2007/halo/tree/a98ce7c5c17ede100020d86964801bfd024fe7b6, one gigatoken call over the text column), avikj (https://github.com/avikj/halo/tree/cc8934b39771a4d5095f3df9e92d07058b4e6625, in-memory Parquet read) and alexgaoth (https://github.com/alexgaoth/halo/tree/77e4a6098a5ed917f7e7daf1c34974304d770ff7, one pass over Arrow text buffers).

The commits after a4409927 take ideas from public entries we read (credited in `builds_on`; our implementations differ and no code is copied): decoding a parquet column in parallel page windows and padding glibc's heap from raunak2007 (https://github.com/raunak2007/halo/tree/46537510e46c3ef8de9d91098baf2bae9de67562), page-batch decode from josepha-mayo (https://github.com/josepha-mayo/halo/tree/a99625b58a880958546e7bdaa6f3d3b37d337160), skipping the transformers tokenizer load inside the clock from himanshu748 (https://github.com/himanshu748/halo/tree/5b82ffeb0a16b0bbebfa0771a4f4ca9362135e7d; we first replaced it with a forked transformers check, and fab3a9e3 now skips that load behind file checks), and the finding that gigatoken and tokenizers can disagree on Unicode 16/17 code points from shiran-yu (https://github.com/shiran-yu/halo/tree/69c394c66d1b34dadc95f5809af872f427cc8206).

fab3a9e3's file checks follow himanshu748's validation of a tokenizer directory before trusting tokenizer.json alone (https://github.com/himanshu748/halo/tree/527c897a87a7cfdc9775452a8e4f2d2d1cff8217, in `builds_on`): refusing an added_tokens.json or tokenizer.model, an `auto_map`, a model type transformers maps to its own class, tokenizer_config.json keys outside a fixed list, and named special tokens tokenizer.json lacks. Our implementation is our own, runs the spot check in a tokenizers-only child, and keeps the stock gigatoken wheel.

The decode under the encoder build takes raunak2007's one decode window per CPU, with one CPU left to the encoder build (https://github.com/raunak2007/halo/tree/7e8069d6e57643e48f1d0d28446cb5d9d8a0864e, in `builds_on`), found by our comparison study of the leading entries; our implementation is our own and builds the stock gigatoken wheel's encoder under the GIL-free pyarrow decode.

## Limits

- Opt-in: without `HALO_BULK_GIGATOKEN_BAKE=1` every bake takes the stock per-row path.
- The bulk path runs only for configurations it replicates (raw-text, unpacked or bfd, one rank, a byte-level or byte-fallback BPE tokenizer gigatoken 0.9.0 loads, a split under 4 GiB, among others); anything else, and any spot-check difference, falls back to the stock path with a WARNING.
- Trust model: with a local tokenizer.json, the bulk ids rest on file checks that transformers would load the tokenizer as that file alone and on a spot check against the tokenizers library's encode, not on a transformers load. Any file check that refuses, or no report within 120 s, loads the tokenizer through transformers as before. The checks' fixed list of tokenizer_config.json keys could go stale with a later transformers.
- glibc's heap padding changes allocator settings for the process (Linux with glibc only).
- The decode runs under the encoder build in the kit's call order and in `prepare_dataset.py` alike; a window that has not started decoding when the build begins decodes after it, slower but with the same ids.
- Exactness is shown on the pinned 100,000 rows for Mistral Small 4's tokenizer and by tests, and the kit's batch_digests matched the base on every repeat; documents outside the per-run spot check are not compared.

The full list, with each condition and fallback, is the manifest's `limitations`.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @JumbikTank, 2026-12-01
