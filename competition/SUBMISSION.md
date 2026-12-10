# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: opt-nemotron
- Model: nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16
- Category (optimization tracks): async-rl (offline GRPO step time); the entry also holds a data-processing change
- Reference row (optimization tracks): nemotron-3.5-lightning-offline-grpo-ep8
- Best-use tracks: modal, lovable
- Team lead: @JumbikTank
- Branch of the public fork that holds the final code: opt/nemotron-bulk-bake

## What changed and why

**Offline GRPO step time (the main row), part 1: packed rows.** The row's config scores log-probs with the chunked sweep (`use_chunked_grpo_logprobs`). Its training forward ran each rank's micro-batch as one padded batch of 8 rows, prompts padded on the left and completions on the right, so the hybrid Mamba and attention layers and the experts all ran over padding. `OfflineGRPOTrainer` now sends that forward through Halo's own packed scorer (`_packed_logps`, which online GRPO already uses): each row trimmed to its real tokens, positions restarting at 0 as alone, kept apart by the flash varlen set (handed over, not derived again per layer) and the family's segment markers. A gate, `packed_rows_refusal`, keeps the padded forward wherever packing could change the step, and the main process logs which path it took.

On Hopper the script's padded-batch default is SDPA, which reads no varlen set, so the gate refused and the step ran as the base did (one launch each on one H200 node: 4.9989 and 4.9988 samples/s/GPU). The script now checks the gate on the checkpoint's config before the load (`packed_rows_refusal_before_load`). Where the run pins no attention, scores through the chunked sweep and the gate admits the model, it asks for the loader's flash pick instead, FlashAttention 3 on Hopper. On Blackwell the request is unchanged, and an SDPA default chosen there (a checkpoint FA4's varlen kernels refuse) is kept.

**Part 2: the Mamba-2 scan on FLA's chunked kernel.** Halo ran Nemotron-H's Mamba-2 scan as an eager fp32 body, one document at a time. On CUDA, a forward that carries no state in or out (every training row) now runs it as flash-linear-attention's `chunk_simple_gla` (`halo/models/families/nemotron_h.py`): q = C and k = B repeated over each group's heads, v = x·dt, gate = A·dt, plus D·x, and each document of a packed row is its own `cu_seqlens` segment from a zero state. Caches, CPU and stateful calls keep the eager body. The backward is FLA's own; where FLA refuses its Triton kernel (SM90 under Triton 3.4.0 to 3.7.0, the kit image's case) Halo's registered torch stand-in runs. On one real layer the output is within 1.6e-3 of the fp32 body, every input gradient within 6e-3, and documents stay exactly separate.

**Data processing (also in this entry).** With `HALO_BULK_GIGATOKEN_BAKE=1`, `halo/data/preprocessed/bulk_text_bake.py` replaces the stock per-document bake with one in-process path: gigatoken 0.9.0 built once from the live `tokenizer.json` encodes the whole split in one call, rows the stock filter drops are dropped and closed with EOS in numpy, and `bfd` packing is an exact replica of TRL's `_pack_bfd(on_seq_length_overflow="truncate")`. A spot check against transformers' own call and a gate keep the stock path, with a WARNING, wherever the bulk path does not replicate the bake.

## Result

On the nemotron-3.5-lightning-offline-grpo-ep8 row, on one 8×H200 node at 6,144 tokens and batch 8, the kit measured commit 986a0629 against the base: 4.99 → 11.7 samples/s/GPU, a gain of 2.336× (+133.6%), outside noise. The run used 3 interleaved repeats per side, 100 steps and seed 42. finite_loss, batch_digests, step1_loss and loss_mean passed on every repeat; the head's step-1 loss is 6.3e-6 from the base's. Peak allocated memory fell from 44.1 to 36.9 GiB. 986a0629 is the scan commit 4dd36abd plus a recompute skip for the packed scorer that did not engage in that run (no launch logged its plan); the private branch merged 986a0629 and then removed the skip, so `halo/` is the measured tree minus that inert code, equal to 4dd36abd's. The packed rows alone (2f5bc09a, kept in experiments/nemotron-3.5-lightning-offline-grpo-ep8-2f5bc09a-h200) measured 1.920×.

On the nemotron-3.5-lightning-data-processing-cpu16 row, on a Modal CPU-only container with 16 pinned CPUs, the bulk bake (code a4409927, which this branch keeps under `halo/`) raised the rate from 3,236.8 to 36,456.4 input rows/s, 11.263× (+1026.32%), with inputs, batch_digests, cold_launches and whole_launch passing on every repeat. The same command on the other 15 CPU rows (experiments/bulk-bake-a4409927-other-rows) gave 6.179× to 13.532×, every check passing.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure nemotron-3.5-lightning-offline-grpo-ep8 --point 6144x8
HALO_BULK_GIGATOKEN_BAKE=1 python scripts/benchmarks/reference/compare.py measure nemotron-3.5-lightning-data-processing-cpu16
```

The first on one 8×H200 node, about 8 minutes from an empty scratch root and HF cache, the model download included. The second on CPUs only, about 3 minutes.

## What it builds on

Halo's own packed scorer (`_packed_logps`, `build_packed_rows`, segment markers) and its offline GRPO trainer. Packing offline GRPO rows into one varlen row and taking FlashAttention 3 in place of Hopper's SDPA are both @Droptops' ideas first, in their opt-hf entries ([fa9ef5ea](https://github.com/Droptops/halo/tree/fa9ef5eac90c31c2d958f076e59c2692f5b24df2), [488d05ad](https://github.com/Droptops/halo/tree/488d05adecf33802d794096445e46b13fb57cc41), both in `builds_on`) on Qwen3-4B's full-logits path. No code is reused from them: this entry packs Nemotron's chunked scorer through Halo's existing packed path and asks for the flash kernel before the load from the gate's own conditions. The idea of running the Mamba-2 scan as FLA's chunked kernel with `cu_seqlens` is @Droptops', from their SMPO entry ([2bc38443](https://github.com/Droptops/halo/tree/2bc384430f03e530a1c4c8e047477365a9809b3f), in `builds_on`): our Dec 10 rival survey read their diff, which is where the idea came from. The session that designed and wrote our scan did not read their code, only that survey; the mapping onto `chunk_simple_gla`, the document bounds, the backward selection and the tests are ours. FLA (flash-linear-attention, in the Halo image) supplies the kernel.

gigatoken 0.9.0 ([PyPI](https://pypi.org/project/gigatoken/0.9.0/)), the stock wheel in the Halo image, as the encoder library. [TRL](https://github.com/huggingface/trl)'s `_pack_bfd(on_seq_length_overflow="truncate")`, which the in-memory BFD replicates and is tested against. Before designing the bake we studied josepha-mayo's gigatoken-based entries (https://github.com/josepha-mayo/halo/tree/34453943efa569e93cf8ce6976416f4ea20654c4); no code from them is used. @mevlanayalcin's opt-hf branch (https://github.com/mevlanayalcin/halo/tree/8d9febc00e0fc1798d6b15c61e45b313fecd8e46) is earlier work on the same idea: its commit 8bd75c0b passes Arrow text to gigatoken's `encode_batch` and packs with an exact BFD in C. Code our research read before the bake was designed, sharing a lever with it, is credited in `builds_on`: raunak2007 (one gigatoken call over the text column), avikj (in-memory Parquet read) and alexgaoth (one pass over Arrow text buffers).

## Limits

The scan applies to every Nemotron-H CUDA training forward without a cache, so beyond this row too (we have not run the SFT rows' loss bands). It takes q, k and v in bf16, so it is not bit-identical to the fp32 body, and its backward's speed depends on the Triton version: a Triton that FLA accepts on Hopper runs FLA's own kernel instead of Halo's stand-in, so timings there may differ.

Offline GRPO packing covers only the chunked scorer's training forwards. The gate keeps the padded forward for tensor, expert-tensor, context or pipeline parallelism, low-precision kernels, a non-flash attention, a family whose attention reads the row index or whose compressed-KV layers pool fixed windows, sequence mixers whose isolation Halo has not measured, GatedDeltaNet without the segment-aware kernels, attention sinks off FA4, and a routed-expert model with `moe_balancing` other than `none` where the rows would otherwise take one padded forward. A pinned attention is kept. bf16 runs are not bit-identical to the base: the packed row runs other GEMM shapes and, on Hopper, another attention kernel.

The bulk bake is opt-in. With `HALO_BULK_GIGATOKEN_BAKE=1` it runs only for a raw-text bake, unpacked or packed `bfd`, with no labels, reasoning-effort column or tokenizer overrides, a fast byte-level or byte-fallback BPE tokenizer, string text under 4 GiB and one rank; anything else, a tokenizer gigatoken cannot load or a spot-check difference falls back to the stock path with a WARNING. Documents outside the spot check are not compared.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @JumbikTank, 2026-12-01
