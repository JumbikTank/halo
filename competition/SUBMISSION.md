# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: opt-meta
- Model: meta-models/Muse-Glimmer-30B
- Category (optimization tracks): async-rl
- Reference row (optimization tracks): muse-glimmer-30b-offline-grpo-fsdp2
- Best-use tracks: modal, lovable
- Team lead: @JumbikTank
- Branch of the public fork that holds the final code: opt/muse-offline-grpo

## What changed and why

Offline GRPO batches are padded twice: prompts on the left, completions on the right. On the full-logits path every linear layer, MLP and the vocabulary projection ran over that padding. `OfflineGRPOTrainer` now flattens each training batch into one row of real tokens with Halo's own `build_packed_rows`. Positions restart for each row, and the FlashAttention varlen boundaries are passed explicitly instead of being inferred. The vocabulary projection runs only at scored positions, and log-probs return to the stock batch-by-completion layout, so the loss code is unchanged. Under RoPE attention depends only on token distance, so restarting positions at 0 changes only rounding. A gate, `padded_rows_refusal`, keeps the stock path wherever packing could change the step: non-flash backends, families whose attention reads row positions or whose isolation Halo has not measured, routed-expert models, and tensor, context or pipeline splits.

The row's config recomputes every decoder layer in backward. With `HALO_OFFLINE_GRPO_SKIP_RECOMPUTE=1`, a training forward whose activations fit in device memory runs with checkpointing off for that step, so backward recomputes nothing; the same kernels run on the same values. The bound is per model and per rank: activations per real token for a dense flash layer, plus the gathered FSDP2 parameters and the gradient shards still to be allocated, against free memory less 15% of the device. Every rank takes the most constrained rank's answer, all layers or none, and a step that does not fit recomputes. It applies only to dense models on flash attention, outside pipeline parallelism, and refuses `gradient_checkpointing_plan: auto`.

In the B300 replay of 4d6ac14c, 92 of the 95 measured steps skipped recompute; steps 56, 60 and 87 did not. We read this from the receipts' step times against the same steps of the packing-only replay: a skipping step took 0.81 of its packing-only time at the median, so recompute was about 19% of the packed step. On H200's 141 GiB this row's steps do not fit, so they recompute as before.

On Hopper the script's padded-batch default is SDPA, which reads no varlen set, so the gate kept the stock path there. Where the run pins no attention, scores full logits and the gate admits the checkpoint but for its attention, the script now asks for the loader's flash pick instead, FlashAttention 3 on Hopper (`padded_rows_refusal_before_load`); our Qwen entry measured this first. On Blackwell an SDPA default is kept, and this row never had one there: its packed path already ran on FlashAttention 4, so on B300 nothing changes.

Size of the change: `git diff --stat 4a6c0a60 0dd217b6 -- halo/` is 7 files, 333 lines added and 10 removed; the script adds 20 lines. Halo's doc rule adds 24 lines under `agent-docs/` and `human-docs/`. Everything under `competition/experiments/` is measurement drivers and receipts.

## Result

On one 8×B300 node at 4,096 tokens and batch 8, with `HALO_OFFLINE_GRPO_SKIP_RECOMPUTE=1` on both sides, commit 4d6ac14c raised throughput from 3.25 to 7.36 samples/s/GPU (2.267×, +126.70%). Peak allocated memory rose from 94.7 to 208.9 GiB per GPU of a B300's 268 GiB: the head keeps the activations it no longer recomputes. The run used 2 interleaved repeats per side, as README allows for this row, with 100 steps and seed 42. finite_loss, batch_digests, step1_loss and loss_mean passed on every repeat. The submitted code adds only the Hopper request above, which this row does not enter on B300. On one 8×H200 node the submitted code measured 1.55 to 3.21 samples/s/GPU (2.077×), every check passing; there the head's peak, 87.6 GiB against the base's 94.8, is the packing-only peak, so that gain is the packed row on FlashAttention 3 (`competition/experiments/muse-glimmer-30b-offline-grpo-fsdp2-a5cd3a47-h200/`). An earlier replay of packing alone (401576fa) measured 1.7950× on 8×B300 (3.28 to 5.88, peak 94.7 to 87.5 GiB); its result stays in `competition/experiments/muse-glimmer-30b-offline-grpo-fsdp2-401576fa/`.

A float64 CPU test (`tests/cpu/trainers/test_offline_grpo_padding_free.py`) runs the stock padded path at its real left-shifted positions against the packed path, on tiny Qwen3 and Muse Glimmer models. Completion log-probs and every gradient of the DAPO loss match. Changing one row leaves every other row's log-probs bit-identical, on CPU and on one B300 with FA4 (`muse-offline-grpo-b300-isolation.json`). `tests/cpu/trainers/test_offline_grpo_skip_recompute.py` checks that skipping recompute leaves log-probs, loss and every gradient `torch.equal` to the checkpointed step.

## How to reproduce

```bash
git clone -b opt/muse-offline-grpo https://github.com/JumbikTank/halo && cd halo
pip install whitehalo==1.3.0 && whitehalo setup
whitehalo shell --scratch /mnt/scratch --env HALO_OFFLINE_GRPO_SKIP_RECOMPUTE=1 -- python scripts/benchmarks/reference/compare.py measure muse-glimmer-30b-offline-grpo-fsdp2 --point 4096x8
```

Eight B300 GPUs on one node; about 13 minutes from an empty scratch root and HF cache, the model download and data build included. The reported comparison ran `competition/relaxed_repeats.py run muse-glimmer-30b-offline-grpo-fsdp2 --base 4a6c0a60420262c1da8de11b32277a0d1bc1581b --repeats 2` in the same way (about 40 minutes on 8×B300, about 50 on 8×H200), then `compare.py report` on its result.

## What it builds on

Halo's own `build_packed_rows`, segment markers and `gradient_checkpointing_plan` layer flags. @Droptops' [opt-hf entry](https://github.com/Droptops/halo/tree/fa9ef5eac90c31c2d958f076e59c2692f5b24df2) packs Qwen offline GRPO batches the same way on H200 (published Dec 6). No packing code is reused from it. This change differs in three ways: it keeps the stock bf16 log-prob precision, it refuses routed experts and families whose attention reads row positions, and it ships isolation and float64 parity tests that include Muse Glimmer. Skipping recompute adapts that entry's [scoped uncheckpointing of decoder layers](https://github.com/Droptops/halo/blob/fa9ef5eac90c31c2d958f076e59c2692f5b24df2/halo/models/families/qwen3.py#L160-L227), rewritten on Halo's layer flags with a per-rank memory bound that ranks agree on. Taking FlashAttention 3 in place of Hopper's SDPA for these rows is also @Droptops' idea first, in their [final entry](https://github.com/Droptops/halo/tree/488d05adecf33802d794096445e46b13fb57cc41); ours asks the loader for its flash pick before the load, from the same gate that decides the packing.

Also earlier than ours, and not used: @mevlanayalcin's [single-device offline GRPO packing](https://github.com/mevlanayalcin/halo/commit/ee39f79b4cc4a4407e47cde735eba7f8dfa9b8ba) (dated Dec 6), and @irajmoradi's [`gc.freeze` in the data bake](https://github.com/irajmoradi/halo/commit/ae8f2b5980c0b928b0322a1a66bb3200b18b9fd4) (dated Dec 7; ours freezes the heap for the training loop). Considered and not built: recomputing only the leading layers on the three steps that do not fit, as @Pranav-Karra-3301's [planner](https://github.com/Pranav-Karra-3301/halo/blob/58787fda921031d0ae12a01bcff796679a8bfa6a/halo/models/gradient_checkpointing_plan.py) does for single-GPU SFT; it would be worth under 1% here. The writeup lists the other techniques we considered and why we left each out.

## Limits

Packing is enabled only on the full-logits offline GRPO path with FlashAttention 2/3/4, for families whose document isolation Halo has measured and whose attention does not read row positions, with no routed experts and no tensor, context or pipeline split. Off Blackwell the script asks for the loader's flash pick in place of the padded SDPA default only where the run pins no attention; a pinned attention is kept. The recompute skip trades memory for speed (peak 94.7 to 208.9 GiB per GPU on B300) and applies only to dense models on flash attention; its bound admits about 5,850 real tokens per rank on Muse Glimmer 30B over 8 B300s, and on 8 H200s this row's steps do not fit and keep recomputing. bf16 runs are not bit-identical to the base: the packed row restarts positions at 0 and runs other GEMM shapes, and on Hopper another attention kernel.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @JumbikTank, 2026-12-01
