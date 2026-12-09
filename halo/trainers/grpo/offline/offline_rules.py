"""Offline GRPO's construction refusals, run before the trainer loads its model or tokenizes its data, and the gate of
its packed chunked scorer."""

from collections.abc import Mapping

from datasets import Dataset

from halo.data.collators.offline_grpo import REF_PER_TOKEN_LOGPS_COLUMN
from halo.model_loading.tokenizer_setup import resolve_tokenizer
from halo.models.attention.gpt_oss_sinks import uses_gpt_oss_sinks
from halo.models.attention.layout import compressed_layer_types, has_gated_delta_net_layers
from halo.models.attention.selection import (
    effective_attn_implementation,
    fa4_varlen_refusal,
    is_flash_attn_implementation,
)
from halo.models.introspection.context_window import is_bounded_length
from halo.models.moe.config_fields import has_routed_experts
from halo.models.moe.family_specs import attention_reads_row_positions, find_moe_family_spec_for_config
from halo.models.segment_markers import (
    GDN_SEGMENT_AWARE_BACKENDS,
    find_unmarked_sequence_mixer,
    packing_isolation_is_measured,
)
from halo.runtime.consensus import reject_across_ranks
from halo.trainers.construction.training_args_overrides import uses_evaluation
from halo.trainers.grpo.offline.reference import ReferenceMode
from halo.trainers.parallelism.pipeline_rules import reject_pp_compute_metrics, reject_pp_peft


def require_tokenizer(processing_class):
    """The tokenizer behind ``processing_class`` (a VLM ``ProcessorMixin`` keeps its token ids on an inner one)."""
    if processing_class is None:
        raise ValueError(
            "OfflineGRPOTrainer requires processing_class: the stored prompts and completions are "
            "tokenized with it at construction, and its pad id pads every batch."
        )
    return resolve_tokenizer(processing_class)


def reject_offline_pp_options(args, parallelism_config, peft_config, compute_metrics) -> None:
    """Its own gate rather than the spine's ``_reject_unsupported_pp_options`` hook, which never sees ``peft_config``
    and ``compute_metrics``, explicit constructor parameters."""
    if parallelism_config is None or not parallelism_config.is_pp_mode:
        return
    if args.use_chunked_grpo_logprobs:
        raise ValueError(
            "use_chunked_grpo_logprobs does nothing under pipeline parallelism: the pipeline drives "
            "stages through the PP loss adapter and never calls _get_per_token_logps, so the last "
            "stage still materializes its own [rows, max_length, vocab] logits plane. Remove it, and "
            "lower per_device_train_batch_size or raise pipeline_parallel_size to fit the plane."
        )
    reject_pp_compute_metrics(
        compute_metrics,
        (
            "this trainer's own "
            "prediction_step returns the loss and NO predictions (loss, None, None) in every "
            "mode, so compute_metrics is never called off-PP either — there is no prediction "
            "convention for the pipeline to reproduce. Serving it under PP would broadcast the "
            "last stage's raw [rows, max_length, vocab] logits to every rank in the chain and "
            "feed metrics a tensor no non-PP run ever produces. Drop compute_metrics; the "
            "objective's own statistics are logged as metrics already."
        ),
    )
    reject_pp_peft(peft_config, explicit_param_trainer="OfflineGRPOTrainer")
    if not is_bounded_length(args.max_prompt_length) or not is_bounded_length(args.max_completion_length):
        raise ValueError(
            f"Pipeline parallelism requires bounded sequences (the P2P buffer shapes freeze on "
            f"the first step): set both max_prompt_length (got {args.max_prompt_length!r}) and "
            f"max_completion_length (got {args.max_completion_length!r}) to positive values."
        )


def forwards_rows_alone(args, parallelism_config, config) -> bool:
    """Whether this run must score each row through the per-row path: a left-padded row's columns are not the positions
    a family's attention reads (:func:`~halo.models.moe.family_specs.attention_reads_row_positions`). Under PP the
    stages forward the collated batch whole, so such a family is refused above one row per batch."""
    if not attention_reads_row_positions(config):
        return False
    if parallelism_config is None or not parallelism_config.is_pp_mode:
        return True
    rows = max(args.per_device_train_batch_size, args.per_device_eval_batch_size if uses_evaluation(args) else 0)
    if rows > 1:
        raise ValueError(
            f"{config.model_type}'s attention reads a token's row index, and offline GRPO under pipeline parallelism "
            f"left-pads a batch's prompts, so a batch of {rows} rows would score its shorter rows at the wrong "
            f"positions. Set per_device_train_batch_size and per_device_eval_batch_size to 1, or drop "
            f"pipeline_parallel_size to take the per-row scorer."
        )
    return False


def packed_rows_refusal(config, parallelism_config, *, rows_alone: bool, moe_balancing: str) -> str | None:
    """Why the chunked scorer forwards a training micro-batch's rows unpacked; ``None`` when it forwards them as one
    packed row instead, each row a document whose positions restart at 0 as they do alone, kept apart by the flash
    varlen set and the family's segment markers. A llama-4 query scale is admitted: it is computed per token from
    ``position_ids``; a family whose attention reads the row index itself is not. ``rows_alone`` is whether the run
    would otherwise forward each row alone (:func:`~halo.trainers.grpo.logprob_scoring.rows_forward_densely`); where it
    takes one padded forward instead, a MoE balancing histogram counts its pad tokens, which a packed row drops."""
    if (refused := _split_refusal(parallelism_config)) is not None:
        return refused
    attn_impl = effective_attn_implementation(config)
    if not is_flash_attn_implementation(attn_impl):
        return f"attn_implementation={attn_impl!r} reads no varlen document boundaries"
    if attn_impl == "flash_attention_4" and (unvalidated := fa4_varlen_refusal(config)) is not None:
        return f"FA4's varlen kernels are not validated with {unvalidated}"
    if uses_gpt_oss_sinks(config) and attn_impl != "flash_attention_4":
        return f"its attention sinks reach no varlen kernel under {attn_impl!r}"
    return _model_refusal(config, rows_alone=rows_alone, moe_balancing=moe_balancing)


def packed_attn_for_chunked_rows(
    requested: str | None, pinned: str | None, checkpoint_config, parallelism_config, *, moe_balancing: str
) -> str | None:
    """``None``, the loader's flash pick (FA3 on Hopper), in place of ``requested`` where that is the padded-batch
    default SDPA (taken off Blackwell), the run pins no attention, and :func:`packed_rows_refusal` admits
    ``checkpoint_config`` but for its attention, with the padded forward a non-FA4 kernel takes: SDPA reads no varlen
    boundaries, so it would keep every micro-batch padded. Otherwise ``requested``. Attention sinks need FA4, so a
    sink-carrying model keeps ``requested``; at batch 1 the rows go alone anyway, so assuming a padded forward only
    refuses more."""
    if requested != "sdpa" or pinned is not None or uses_gpt_oss_sinks(checkpoint_config):
        return requested
    if _split_refusal(parallelism_config) is not None:
        return requested
    rows_alone = attention_reads_row_positions(
        checkpoint_config
    )  # off FA4, rows go alone only for this, or at batch 1
    if _model_refusal(checkpoint_config, rows_alone=rows_alone, moe_balancing=moe_balancing) is not None:
        return requested
    return None


def _split_refusal(parallelism_config) -> str | None:
    pc = parallelism_config
    if pc.is_tp_mode or pc.is_expert_tp_mode or pc.is_cp_mode or pc.is_pp_mode:
        return "tensor, context or pipeline parallelism splits the rows"
    if pc.lowp.enabled:
        return "low-precision kernels are unchecked on a packed row"
    return None


def _model_refusal(config, *, rows_alone: bool, moe_balancing: str) -> str | None:
    spec = find_moe_family_spec_for_config(config)
    if spec is not None and spec.attention_reads_row_positions:
        return "its attention reads a token's row index"
    if compressed_layer_types(config):
        return "its compressed-KV layers pool windows cut at fixed row indices"
    if not packing_isolation_is_measured(config) or find_unmarked_sequence_mixer(config) is not None:
        return "its sequence mixers are not known to keep packed documents apart"
    if has_gated_delta_net_layers(config) and not all(available() for _, available in GDN_SEGMENT_AWARE_BACKENDS):
        return "its GatedDeltaNet layers lack the segment-aware kernels"
    if not rows_alone and has_routed_experts(config) and moe_balancing != "none":
        return f"moe_balancing={moe_balancing!r} counts the pad tokens of the padded forward this run takes"
    return None


def resolve_pp_max_length(args, parallelism_config) -> int | None:
    """The fixed shape every pipeline batch pads to, which bounds the P2P buffers: the two caps' sum. ``None`` off PP."""
    if parallelism_config is None or not parallelism_config.is_pp_mode:
        return None
    return args.max_prompt_length + args.max_completion_length


def reject_offline_cp_options(parallelism_config, ref_model, reference_mode: ReferenceMode) -> None:
    if parallelism_config is None or not parallelism_config.is_cp_mode:
        return
    if reference_mode is not ReferenceMode.RUN_START:
        raise ValueError(
            "Offline GRPO with CP requires a full policy fine-tune: PEFT and native expert LoRA are "
            "not validated under offline-GRPO CP (their adapter checkpoint path, and at kl_beta > 0 "
            "their adapter-disabled reference). Fully fine-tune the policy, or drop context parallelism."
        )
    if ref_model is not None:
        raise ValueError(
            "Offline GRPO with CP scores its run-start reference through the distributed policy. "
            "An explicit ref_model would never be read. Drop ref_model."
        )


def reject_encoder_decoder(model) -> None:
    """The objective scores each completion as the continuation of its prompt in one causal sequence."""
    if model.config.is_encoder_decoder:
        raise ValueError(
            f"OfflineGRPOTrainer trains decoder-only models; {type(model).__name__} is an encoder-decoder. "
            "The objective scores each completion as the continuation of its prompt in one causal sequence."
        )


def reject_unsupported_reference_input(
    train_dataset, eval_dataset, *, active: bool = True, presharded: bool = False
) -> None:
    """COLLECTIVE; inert unless ``active``. Refuse the splits a run-start reference sweep cannot score."""
    if not active:
        return
    reason = None
    if presharded:
        reason = (
            "Offline GRPO reference precompute is not supported with a pre-sharded dataset; load the same "
            "unsharded dataset on every rank."
        )
    elif not isinstance(train_dataset, Dataset):
        reason = (
            "Offline GRPO KL reference preparation requires a finite datasets.Dataset training split, not "
            "streaming or schema-less input."
        )
    elif isinstance(eval_dataset, Mapping):
        reason = (
            "Offline GRPO constructor KL reference preparation requires one finite evaluation Dataset. Use "
            "evaluate() for named tokenized splits after construction."
        )
    elif eval_dataset is not None and not isinstance(eval_dataset, Dataset):
        reason = "Offline GRPO KL reference preparation requires a finite datasets.Dataset evaluation split."
    elif any(
        REF_PER_TOKEN_LOGPS_COLUMN in split.column_names
        for split in (train_dataset, eval_dataset)
        if split is not None
    ):
        reason = (
            "Supplied ref_per_token_logps are not supported by offline GRPO full-finetuning KL; load an "
            "unsharded dataset and let the trainer prepare its checkpointed run-start reference."
        )
    reject_across_ranks(reason, "Validating offline GRPO reference inputs", exc_type=ValueError)
