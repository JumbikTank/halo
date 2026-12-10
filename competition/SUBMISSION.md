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

The stock raw-text bake tokenizes one document per call in 16 map workers, rebuilds the tokenizer in each, writes Python lists of ids through Arrow, runs a second pass to filter the rejected rows and, for a packed bake, packs each block of rows with TRL's BFD in the workers. With `HALO_BULK_GIGATOKEN_BAKE=1`, `halo/data/preprocessed/bulk_text_bake.py` replaces that with one in-process path; the tokenization row times `load_input_dataset` and `tokenize_dataset` directly, so it exercises the tokenizer load, the sample read, the one-call encode and the numpy close, and neither the pack nor the write:

- **Tokenizer checked in a fork while gigatoken encodes.** `load_tokenizer` forks a process that loads the tokenizer through transformers, runs the bulk path's tokenizer checks and transformers' own call on the spot check, and confirms that the loaded backend serializes to the model's tokenizer.json byte for byte. Meanwhile the parent builds gigatoken 0.9.0's encoder from that file and encodes the whole split in one call on its thread pool. The parent's ids stand only on the process's report; otherwise the parent loads the tokenizer itself (as before), or takes the per-row path on a refusal. It waits at most 120 s for the report. Both loads hold their own process's GIL, so a thread could not overlap them; a fork can.
- **glibc heap padding.** From the fork until the report, glibc's heap grows 256 MiB at a time and is trimmed only past 1 GiB free (Linux, glibc only), so the many grow-and-free cycles of the loads stop faulting pages in again.
- **Parquet read in page windows.** The local sample's large string column is cut into windows of whole pages, each decoded by pyarrow's own reader, on 16 threads; a layout it does not recognize is read by `pq.read_table`. No `datasets` cache is written.
- **One buffer, closed in numpy.** The text column's chunks are joined in parallel into one buffer, without cast, combine or fill-null copies; rows the stock filter drops (None or empty text) are dropped, EOS is appended and unpacked rows are cut in numpy, at the stock writer's widths (int32 ids, int8 mask).
- `bfd` packing is an exact replica of TRL's `_pack_bfd(on_seq_length_overflow="truncate")` over the same row blocks, formed after the filter, then one gather; Halo's own writer and metadata stamp the artifact.

The spot check covers the backend probes, every added token in context, 16 of the split's documents, the longest one up to a size bound and every document holding a code point RE2's Unicode tables leave unassigned (Unicode 16/17 letters and marks, where gigatoken and tokenizers can disagree). A gate keeps the stock per-row path, with a WARNING, for configurations the bulk path does not replicate, for a tokenizer gigatoken cannot load and for any spot-check difference; without the variable nothing changes.

## Result

On the inkling2-small-tokenization-cpu16 row, on a Modal CPU-only container (no GPU) with 16 pinned CPUs, commit 5c71cf47 raised the rate from 3,370,204.8 to 63,757,933.9 text-tokens/s, a gain of 18.918× (+1791.81%), outside noise. The run used 3 interleaved repeats per side and one discarded warm-up launch per side. The kit's checks (inputs, batch_digests, cold_launches, whole_launch) passed on every repeat: every output row's ids match the base bit for bit. Earlier evidence, each kept in its own directory or noted in the manifest: 7458e9cd (the same path without the 120 s bound) gave 3,529,602.6 → 65,060,951.2 text-tokens/s, 18.433×; a4409927, the previous measured commit, gave 3,680,553.7 → 28,526,985.5, 7.7507× (experiments/inkling2-small-tokenization-cpu16-a4409927); 7346da59, on a container with a B300 attached and unused, gave 7.3189× (experiments/inkling2-small-tokenization-cpu16-7346da59-b300). The same command on a4409927 for the other 15 CPU rows (experiments/bulk-bake-a4409927-other-rows) gave 6.179× to 13.532× over all 16 rows, every check passing on every repeat.

## How to reproduce

```bash
HALO_BULK_GIGATOKEN_BAKE=1 python scripts/benchmarks/reference/compare.py measure inkling2-small-tokenization-cpu16
```

CPU-only work on 16 pinned CPUs; about 2 minutes from an empty scratch root and HF cache, the tokenizer download and sample build included.

## What it builds on

gigatoken 0.9.0 ([PyPI](https://pypi.org/project/gigatoken/0.9.0/)), the stock wheel in the Halo image, as the encoder library; Halo already ships it as an optional per-row tokenizer backend, and this entry uses it in one in-process bulk call. [TRL](https://github.com/huggingface/trl)'s `_pack_bfd(on_seq_length_overflow="truncate")`, whose behaviour the in-memory BFD replicates and is tested against. Halo's own writer, metadata stamp and rejected-row report.

Before designing this entry we studied josepha-mayo's gigatoken-based entries: their Qwen CPU16 data-processing entry and their Nemotron tokenization entry (https://github.com/josepha-mayo/halo/tree/34453943efa569e93cf8ce6976416f4ea20654c4), which runs a patched gigatoken build through its own Rust loader. No code from them is used: this entry calls the stock gigatoken 0.9.0 wheel once, in process, inside Halo's data path, and packs with an exact TRL-style BFD.

@mevlanayalcin's opt-hf branch (https://github.com/mevlanayalcin/halo/tree/8d9febc00e0fc1798d6b15c61e45b313fecd8e46, listed in `builds_on`) is earlier work on the same idea: its commit 8bd75c0b passes Arrow text to gigatoken's `encode_batch`, packs with an exact BFD in C and reads the Parquet file directly. Our lead read that branch's writeup and manifest the day before this entry was designed; our logs show no session opening its code.

Code our research read before this bake was designed, sharing a lever with it, is credited in `builds_on`: raunak2007 (https://github.com/raunak2007/halo/tree/a98ce7c5c17ede100020d86964801bfd024fe7b6, one gigatoken call over the text column), avikj (https://github.com/avikj/halo/tree/cc8934b39771a4d5095f3df9e92d07058b4e6625, in-memory Parquet read) and alexgaoth (https://github.com/alexgaoth/halo/tree/77e4a6098a5ed917f7e7daf1c34974304d770ff7, one pass over Arrow text buffers).

This version's three commits take ideas from public entries we read (credited in `builds_on`; our implementations differ and no code is copied): decoding a parquet column in parallel page windows and padding glibc's heap from raunak2007 (https://github.com/raunak2007/halo/tree/46537510e46c3ef8de9d91098baf2bae9de67562), page-batch decode from josepha-mayo (https://github.com/josepha-mayo/halo/tree/a99625b58a880958546e7bdaa6f3d3b37d337160), skipping the transformers tokenizer load inside the clock from himanshu748 (https://github.com/himanshu748/halo/tree/5b82ffeb0a16b0bbebfa0771a4f4ca9362135e7d; we measured that approach and replaced it with the forked check), and the finding that gigatoken and tokenizers can disagree on Unicode 16/17 code points from shiran-yu (https://github.com/shiran-yu/halo/tree/69c394c66d1b34dadc95f5809af872f427cc8206).

## Limits

Opt-in: without HALO_BULK_GIGATOKEN_BAKE=1 every bake takes the stock per-row path. With it, the bulk path runs only for a raw-text bake (not VLM), unpacked or packed bfd, with no completion-only labels, no reasoning-effort column, no pad/eos/bos/chat-template override, a fast byte-level or byte-fallback BPE tokenizer using transformers' own call with split_special_tokens off, a string text column on an unindexed split under 4 GiB, and one rank; any other split falls back to the stock path with a WARNING naming the variable and the reason. A tokenizer gigatoken 0.9.0 cannot load (its 'Byte remapping failed' error) or a spot-check difference falls back the same way, with the WARNING 'HALO_BULK_GIGATOKEN_BAKE=1, but the <split> split is tokenized row by row: <reason>'. The bake forks a process (multiprocessing's fork start method) that loads the tokenizer through transformers and checks it; the ids gigatoken encodes from the local tokenizer.json stand only when that process reports that the loaded tokenizer passes the bulk path's checks and its backend serializes to tokenizer.json byte for byte. A refusal falls back to the per-row path; any other report (a backend that differs from the file, an error, the process dying, or no report within 120 s, after which the process is killed) makes the parent load the tokenizer itself and build gigatoken's encoder from it, as a4409927 did, so such a run is slower but not different. A model directory without a local tokenizer.json takes that in-process load from the start. The fork copies the parent at the moment of the call; a library that holds a lock in another thread then could stall the child, which the 120 s bound covers. glibc's heap is padded (M_TOP_PAD 256 MiB, M_TRIM_THRESHOLD 1 GiB) from the fork until the report, then restored to glibc's defaults; only on Linux with glibc, and not when the environment sets MALLOC_TOP_PAD_ or MALLOC_TRIM_THRESHOLD_. The page-window parquet decode covers flat string columns of the layouts it recognizes; any other layout is read by pq.read_table. It holds the split's ids in memory; the in-memory parquet read is bounded by the file's decoded size against the same 4 GiB. Exactness is shown on the pinned 100,000 rows for the Inkling 2 and Nemotron 3.5 tokenizers and by tests; each run spot-checks the backend probes, every added token in context, 16 documents up to 32 KiB, the longest one up to 256 KiB and every kept document holding a code point RE2's Unicode tables leave unassigned (Unicode 16/17 letters and marks, where gigatoken 0.9.0 and tokenizers 0.23.1 can disagree; none in the pinned sample) against transformers' own call. Documents outside that check are not compared, so it is not a proof for every input.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @JumbikTank, 2026-12-01
