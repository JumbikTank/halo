# Offline GRPO

Offline GRPO trains on pre-collected, off-policy data: several completions per prompt, each with a pre-computed reward. Trainer `OfflineGRPOTrainer`, script `scripts/training/grpo/offline.py`, config `OfflineGRPOConfig` ([field reference](../../reference/configuration-reference.md#offlinegrpoconfig)).

- **Models:** decoder-only, text-only. An encoder-decoder model is refused at construction, and the script refuses an image column.
- **Parallelism:** EP, TP, EP+TP, EP+ETP, pure ETP (`ep_size=1`), CP, EP+CP, PP, PP+EP and PP+ETP.
- **CP:** full fine-tuning only. PEFT and native expert LoRA are rejected under CP, even at `kl_beta: 0`.
- **PP:** full fine-tuning with both `max_prompt_length` and `max_completion_length` set; rows pad to the two caps' sum. `use_chunked_grpo_logprobs`, `compute_metrics` and PEFT are refused ([Trainer support](../../parallelism/pipeline-parallelism.md#trainer-support)).

![Offline GRPO pipeline: per-group advantages at tokenization, then a floored per-token loss with optional k3 KL, normalized by loss_type](../../assets/diagrams/offline_grpo_pipeline.png)

## Dataset

Three conversational columns. A group is one **row**: put every completion of a prompt in one row, since two rows with the same prompt stay two groups.

| Column | Type | Contents |
|---|---|---|
| `prompt` | `list[dict]` | Message list (`{"role", "content"}`) |
| `completions` | `list[list[dict]]` | One message list per completion (typically 4–16) |
| `rewards` | `list[float]` | One reward per completion |

```jsonl
{"prompt": [{"role": "user", "content": "What is 2+2?"}], "completions": [[{"role": "assistant", "content": "4"}], [{"role": "assistant", "content": "5"}]], "rewards": [1.0, -0.5]}
```

- A singleton or exactly-tied group gets advantage 0 under every method, and so does any group whose IQR is 0 under `robust` (one success among seven failures).
- A `completions`/`rewards` length mismatch, an empty tokenized prompt, or a non-finite reward raises, naming the row or group.
- Strict templates (Qwen3.5) work: the script renders `prompt + completion` and strips the prompt.
- A `tools_field` column is passed as `tools=`, and a `reasoning_effort_field` column as `reasoning_effort=`.
- Every split, one passed to `evaluate()` included, must be a map-style `datasets.Dataset`: the sampler cuts rows by group, and anything else raises.

`scripts/inference/reward_model/rejection_sample.py` emits this shape with `--output_format offline_grpo`. `scripts/before_training/score_offline_grpo.py` writes the `rewards` of rows that carry only `prompt` and `completions` with any reward terms, a `whitecircle` term included ([Offline GRPO](rewards/whitecircle.md#offline-grpo)).

## Configuration

```yaml
model_name_or_path: Qwen/Qwen3.6-35B-A3B
dataset:
  - path/to/gsm8k_<model>_offline_grpo.jsonl
advantage_method: quantile_norm
loss_type: dapo
kl_beta: 0.0
initial_min_log_prob: -0.5
max_prompt_length: 512
max_completion_length: 6144
expert_parallel_size: 8
learning_rate: 5.0e-06
```

Per token the default `policy_gradient_formulation: prob_weighted` trains `-(π·A)`, and `reinforce` trains `-(log π·A)`. `min_log_prob` floors the log-probs of negative-advantage rows only, below 0, ramped linearly from `initial_min_log_prob` when that is set (refused with no floor to ramp toward). `kl_beta` is the k3 KL coefficient (Schulman's KL estimator, [Reference model](#reference-model)). Types and defaults: [OfflineGRPOConfig](../../reference/configuration-reference.md#offlinegrpoconfig).

- The shipped recipes run `learning_rate: 5.0e-06`, the top of the SFT full-FT band; a wider batch helps ([sizing](../sft.md#learning-rate-and-global-batch-size)).
- Both length knobs truncate, and the tokenizer's window is pinned only when both are bounded. A completion cut at its cap gets no EOS, so it is never taught to stop there.

### Advantages

Rewards map to advantages per group at preprocessing, then clip to `[-10, 10]`.

| `advantage_method` | Formula | Best for |
|---|---|---|
| `quantile_norm` (default) | inverse normal CDF of ranks | ordinal or outlier-heavy rewards |
| `z_norm` | `(r - mean) / (std + ε)` | normal reward distributions |
| `minmax` | `2(r - min)/(max - min) - 1` | bounded `[-1, +1]` advantages |
| `quantile_uniform` | uniform from ranks | most outlier-tolerant |
| `robust` | `(r - median) / IQR` | extreme outliers |

- `best_completion_emphasis` takes `0.0` (off), a float above `1.0` (`2.0` = 2× weight) or `"auto"` (`3.0 + 2.0·std/(1.0 + std)`); any other value raises.
- `drop_degenerate_groups: true` raises if it empties the dataset. Near-ties are kept at full scale under the rank methods.

### Loss types

Each row carries the weight `w = 1/group_size`, and the loss divides by one denominator over every row of the optimizer step: all accumulation micro-batches on every data-parallel rank, a shorter last window included. How `per_device_train_batch_size`, `gradient_accumulation_steps` and the data-parallel ranks split the step's rows changes no row's weight. With `T` a row's supervised tokens and the sums over the step's rows:

| `loss_type` | Row weight in the step | Use |
|---|---|---|
| `dapo` (default) | `w·T / Σ w·T`: every token of the step at its row's `w` | the token-level form, TRL's `dapo` without importance ratios |
| `grpo` | `w / Σ w`, over the row's mean token loss | completions of very different lengths, each counting alike |
| `dr_grpo` | `w·T / (Σ w × max_completion_length)` | no length bias from the denominator; a `null` cap raises at init |

- A group counts equally only approximately. The sampler deals a group's rows across steps, and each step divides by the weights of the rows it holds, so a group's share follows how many of its rows share a step. With group sizes 4 to 16, a simulation put the largest groups about 27% above the smallest at 8 rows per step and about 3% at 64.
- `loss_type: bnpo` raises when the config is built, from a YAML, a CLI flag or Python, and names the two forms to choose from: `dapo`, the step-wide token mean, and `grpo`, every completion alike whatever its length.
- A step whose rows hold no supervised token divides its zero `dapo` numerator by 1; a weighted token count below 1 is a real denominator.
- Evaluation keeps per-batch normalization: each evaluation batch divides by its own rows, so `eval_loss` depends on `per_device_eval_batch_size` and is not the estimator the train loss is.

### Row positions

DeepSeek-V4 and the towers that scale queries by position (Mistral 4, Ministral 3 and Devstral Small 2) read a token's row index in attention. DeepSeek-V4's compressors cut KV windows at fixed indices, and the llama-4 query scale steps at a position. A left-padded row would score as another row, so these models always take the chunked scorer, which forwards each row alone, trimmed to its real tokens. `attention_reads_row_positions` decides it: the family spec's flag, or a nonzero `llama_4_scaling_beta` in the tower's `rope_parameters`. At `per_device_train_batch_size` above 1 that is one forward per row before each backward. PP's stages forward the collated batch whole, so DeepSeek-V4 under PP is refused above one row per batch.

### Memory: chunked log-probs

The default full-logits path keeps the logits of the scored completion positions, the memory peak on wide vocabularies with long completions (twice per micro-batch where the reference is scored live). A padded batch keeps `[B, T_completion + 1, vocab]`. `use_chunked_grpo_logprobs: true` computes the same log-probs from `last_hidden_state` with a vocab-chunked softmax. CP always takes this path, as do the [row-position families](#row-positions). Limits: [Chunked log-probs](../async-grpo/performance.md#chunked-log-probs).

On the full-logits path, a training forward runs padding-free: each row's prompt and completion, pads dropped, are packed into one row of documents that restart at position 0, with the flash varlen boundaries handed to the model, and only the real completion tokens' logits are kept. A batch with no padding, batch 1 among them, takes it too; a lone document gets the one-segment set the SFT collators hand a one-document batch ([One-document batches](../../data/collators.md#one-document-batches)), which spares the per-layer host sync transformers' flash path spends checking the row for packing. The log-probs come back in the padded `[B, T_completion]` layout. TP, CP or PP, low-precision kernels, a non-flash attention, attention that reads row positions, sequence mixers not known to keep documents apart, routed experts, and the chunked and pipeline scorers stay padded; the main process logs which path it took and, when padded, why. Off Blackwell the padded-batch default is SDPA, which reads no varlen set; where a run pins no attention and the gate admits its checkpoint but for the attention, the script asks for the loader's flash pick instead (FlashAttention 3 on Hopper), so the flattened rows run there too.

### Memory: skipping recompute

With `gradient_checkpointing: true`, every backward recomputes each decoder layer's forward. On a small model whose step is bound by kernel launches rather than GPU work, that second forward is a large share of the step. `HALO_OFFLINE_GRPO_SKIP_RECOMPUTE=1` runs a training micro-batch's policy forward uncheckpointed when its activations fit: 48 hidden states per layer for each token the forward runs, the real tokens where the rows flatten and the batch's padded tokens otherwise (Qwen3-4B keeps about 38, [Activations](../../reference/gpu-training-theory.md#activations)), plus the gradients the backward has yet to allocate, must fit the device's free bytes, less 15% of the device. A micro-batch that does not fit runs checkpointed. The layers' flags return to their values after the forward. The forward and backward run the same kernels on the same values, so the loss and every gradient are bitwise those of the checkpointed step on deterministic kernels. The first micro-batch that skips logs `Offline GRPO: skipping activation recompute where the step fits in memory`.

- It applies to dense models on a flash attention backend only, as the bound was measured on one (eager and SDPA attention may keep `[S, S]` scores), and does nothing under PP or CP.
- Construction refuses it with `gradient_checkpointing_plan: auto`, whose measured step would see no recompute.
- Every rank must set it alike. A multi-rank run agrees each micro-batch's choice in one all-reduce, since a rank recomputing a layer its peers do not would issue collectives they never join.

Independent of the switch, offline GRPO freezes the Python objects alive at train start out of the cyclic garbage collector (`GCFreezeCallback`), so a full collection does not walk the model and the dataset mid-step.

### Step time: the compiled packed layer

A padding-free training forward of one short document (batch 1) on Qwen3 dense is bound by kernel launches: Qwen3-4B's eager layers launch each norm, rotary, activation and residual add through Python wrappers, and the GPU idles most of the step. Where the model qualifies, offline GRPO runs such a forward's decoder layers through one `torch.compile`d function (`halo/models/packed_decoder_layers.py`): transformers' own Qwen3 layer math with the token count symbolic, its norms, rotary and residuals fused, cuBLAS matmuls, FA3 called through a `halo::fa3_causal_varlen_*` op pair (`halo/models/attention/fa3_varlen.py`), and the backward one compiled graph. Only the fused kernels' rounding differs from the eager ones'. The layer compiles and warms forward and backward when the trainer is built, one row per token-count range its graphs serve, so no step compiles; the log says `compiling the packed decoder layer`, or why the layers run eagerly.

- It applies to a dense `qwen3` model on `flash_attention_3` with SiLU, no attention dropout, no sliding window, plain bias-free projections (no PEFT) and unsharded parameters, on the padding-free path, outside `torch_compile`.
- It serves a grad-enabled forward whose q head-rows (tokens × attention heads) stay under 131,072, the calls liger-kernel 0.8.4 sends to its Triton rotary: every step at batch 1, and the shorter packed steps of a larger batch. A longer forward keeps the eager layers and their kernels, the CuTe DSL rotary liger-kernel picks there included.
- On one H200, Qwen3-4B at sequence 6,144 and batch 1 (`qwen3-4b-offline-grpo-1gpu`, `HALO_OFFLINE_GRPO_SKIP_RECOMPUTE=1`), the step's median falls from 131.7 to 108.9 ms, and to 94.3 ms with the [multi-tensor AdamWBF16 launch](../../optimization/bf16-optimizer.md) on Hopper. Warming adds about 15 s before the first step on a cold compile cache.

### MoE balancing

`moe_balancing: aux_loss` warns and does nothing (a policy-gradient loss adds no router aux term), or raises at construction with `output_router_logits` on and a positive `router_aux_loss_coef`. `bias_update` works on a family whose bias exports ([Callbacks](../callbacks.md#balancingbiascallback)). The recipes set `none`.

### Reference model

At `kl_beta > 0` the loss adds a k3 KL to a reference policy (log-ratio capped at 5 nats).

| Policy | Reference scoring |
|---|---|
| Full fine-tuning | One sweep of the run-start policy over the train and evaluation splits before the first update; no second resident model. Same lifecycle under CP |
| Full fine-tuning with a frozen `ref_model` (outside CP) | That model is swept once and released |
| PEFT (outside CP) | Live at every step with the adapters disabled; no sweep, no sidecar |
| Native expert-only LoRA | Live at every step against a required frozen base `ref_model`, which the script loads from `model_name_or_path` (never the resume checkpoint) with the policy's revision, attention and sinks settings |

A supplied reference is moved to the policy's device and frozen in eval mode. A run without KL rejects an unused `ref_model`.

#### The sweep

- It needs finite, unsharded `datasets.Dataset` splits. A pre-sharded dataset or a supplied `ref_per_token_logps` column is refused by the script before the model loads and by the trainer at construction. With KL off, PEFT or expert LoRA, neither restriction applies and unused reference columns are dropped.
- It finishes before step 1 and does not rerun on resume.
- Global rank 0 writes the scores on shared storage, each node's local rank 0 on node-local storage; every rank memory-maps the merged file. A write, merge or mapping failure on any rank raises on every rank.
- DPO and KTO share this persistence and resume lifecycle ([Checkpoints](../../reference/checkpoints.md#what-gets-saved)).

#### Resume

Every checkpoint carries the raw completion-token scores in `reference_logps.pt`, which a resume restores as the original anchor (the `min_log_prob` clamp is applied live).

- Token digests, row counts, reference settings and scoring precision must match: fp32 on the chunked and CP paths, the compute dtype on the full-logits path. A bf16 or fp16 resume off CP that toggles `use_chunked_grpo_logprobs` is refused with the regeneration steps.
- Non-finite scores or rank-divergent reference values raise.
- From Python, pass the resolved `resume_checkpoint` at trainer construction and the same path to `train()`.

A KL checkpoint without its sidecar cannot resume, since rescoring would anchor to the trained weights. The refusal gives the recovery flags. Either:

- copy `reference_logps.pt` from a complete checkpoint, or
- run one step of the same tokenized splits and configuration from the exact original model and revision into a scratch output, and copy its `checkpoint-1/reference_logps.pt` over (to each node, with node-local storage). Supplied scores and pre-sharded KL datasets are refused here too.

#### Scratch cache

The mapped files live under `_reference_cache/<launch>/` in `output_dir` for the whole run (a resume maps a hard link or copy of the sidecar). Hub uploads, export copies and the fresh-output-dir check skip it.

- Each new cache removes only the other launches' scratch whose `_reference_cache/<launch>.lock` it can take: a finished run's goes, a still-running job's stays. A mount without locks removes nothing.
- Host-local locks (NFS `nolock`, Lustre `localflock`, most FUSE mounts) cannot see a job on another host; give that job its own `output_dir`.

#### Evaluating new rows

`evaluate(new_tokenized_dataset)` reuses the original scores for token-identical rows and keeps new rows' scores for the run. Unseen rows need the exact original frozen policy:

- outside CP, pass the run-start weights as `original_reference_model`, fully frozen and in eval mode;
- under CP, declare evaluation splits before training.

## Launch

```bash
torchrun --nproc_per_node=8 scripts/training/grpo/offline.py \
    examples/grpo/offline/qwen3_5/offline-grpo-qwen3.6-35b-a3b-gsm8k.yaml --expert_parallel_size=8
```

`halo launch grpo/offline <config> --nproc 8` builds the same line. From Python, load the model through `load_distributed_model` and pass the same `ParallelismConfig` to the trainer.

## Testing a setup

Run `max_steps: 10` with `save_strategy: "no"` on a slice of the data first. A bad `loss_type`, `advantage_method` or `policy_gradient_formulation` fails when the config is parsed.

- CPU: `pytest tests/cpu/grpo -m cpu`.
- GPU, under `tests/gpu/`: `trainers/grpo/test_offline_grpo*.py`, `parallelism/{cp,combined}/test_*cp_grpo_scoring.py` (CP1 vs CP2/CP4), `trainers/lora/test_lora_offline_grpo*.py`; under pipeline parallelism `parallelism/pp/test_pp_offline_grpo*.py` and, for save, exact resume and export, `parallelism/pp/test_pp_trainer_checkpoints.py --trainer offline_grpo` / `offline_grpo_kl`.

## What to watch

Per-sample diagnostics, split by advantage sign, once per log step:

- `{positive,negative}/{logps,pg_objective,kl,ref_logps}_{mean,std,min,max,range}`, plus the pre-clamp `negative/*_unclamped_*`. `kl` and `ref_logps` exist only at `kl_beta > 0`.
- `min_log_prob_restriction`: the live clamp floor.
- Evaluation prefixes every key with `eval_`.

Read `positive/logps_mean` (stable or rising), `negative/logps_mean` (falling) and `positive/pg_objective_mean`.

| Symptom | Cause | Fix |
|---|---|---|
| Loss NaN or exploding | Low-probability tokens on negative-advantage rows | Raise `min_log_prob` toward 0, or lower `max_grad_norm` below its `1.0` default |
| `positive/pg_objective_mean` falls through training | Distribution shift from the offline data | Add `kl_beta: 0.05`, lower the learning rate |
| `Batch-count equalization left 0 full batches` | The split is too small for this world size | Lower `per_device_train_batch_size`, shrink the world |
| OOM | Full-vocab logits over long completions | `use_chunked_grpo_logprobs: true`, lower the batch or `max_completion_length`, or raise EP size |

## Related pages

[Online GRPO (RLVR)](online.md) · [Async GRPO with Environments](../async-grpo/README.md) · [Pipeline Parallelism](../../parallelism/pipeline-parallelism.md) · [Trainer Architecture](../../reference/trainer-architecture.md)
