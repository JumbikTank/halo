"""Text row processors: the per-row chat render and tokenization a coordinated map runs over a text corpus."""

import functools
import json
from collections.abc import Callable
from copy import deepcopy
from typing import Any

from tokenizers.processors import ByteLevel, TemplateProcessing
from transformers import PreTrainedTokenizer, PreTrainedTokenizerFast

from halo.data.chat_render import (
    render_chat_template,
    render_conversation,
    tokenize_rendered,
    tokenize_training_conversation,
)
from halo.data.conversation import (
    TEMPLATE_COLUMN_KNOBS,
    chat_template_kwargs,
    reject_image_content,
    resolve_json_value,
)
from halo.data.pipeline.rejected_rows import build_rejection_row
from halo.models.introspection.context_window import is_bounded_length

_TEXT_RENDER_KNOBS = (
    "conversation_field",
    "system_prompt",
    "model_supports_system_role",
    "interleaved_thinking",
    *TEMPLATE_COLUMN_KNOBS,
)


def text_render_kwargs(args) -> dict[str, Any]:
    """One dict for a text renderer and its map-cache key, so the key cannot miss a knob the render reads."""
    return {name: getattr(args, name) for name in _TEXT_RENDER_KNOBS}


def render_row_conversation(
    row: dict[str, Any],
    tokenizer: PreTrainedTokenizer,
    conversation_field: str,
    system_prompt: str | None = None,
    model_supports_system_role: bool = True,
    add_generation_prompt: bool = False,
    interleaved_thinking: bool = False,
    tools_field: str | None = None,
    reasoning_effort_field: str | None = None,
) -> str:
    """``add_generation_prompt`` drops the final message: on the generation-eval path the trailing assistant turn is
    the reference answer to regenerate."""
    conversation = resolve_json_value(row[conversation_field])
    if add_generation_prompt:
        conversation = conversation[:-1]

    return render_conversation(
        tokenizer,
        conversation,
        row,
        conversation_field=conversation_field,
        system_prompt=system_prompt,
        model_supports_system_role=model_supports_system_role,
        add_generation_prompt=add_generation_prompt,
        interleaved_thinking=interleaved_thinking,
        tools_field=tools_field,
        reasoning_effort_field=reasoning_effort_field,
    )


def tokenize_training_row(
    row: dict[str, Any],
    tokenizer: PreTrainedTokenizer,
    eos_token_ids: frozenset[int],
    *,
    conversation_field: str,
    **render_kwargs,
):
    """One row's whole conversation as an untruncated training row (:func:`tokenize_training_conversation`)."""
    return tokenize_training_conversation(
        tokenizer,
        resolve_json_value(row[conversation_field]),
        row,
        eos_token_ids,
        conversation_field=conversation_field,
        **render_kwargs,
    )


def prepare_generative_row(row, tokenizer, max_length, tools_field=None, reasoning_effort_field=None):
    """``row["prompt"]`` messages to a tokenized, padded generation prompt, capped at a bounded ``max_length``."""
    reject_image_content(row["prompt"], "prompt field 'prompt'")
    constructed_prompt = render_chat_template(
        tokenizer,
        row["prompt"],
        add_generation_prompt=True,
        **chat_template_kwargs(
            row, interleaved_thinking=False, tools_field=tools_field, reasoning_effort_field=reasoning_effort_field
        ),
    )
    # An unset cap means no cap: HF resolves `truncation=True, max_length=None` to the model_max_length.
    return tokenize_rendered(
        tokenizer,
        constructed_prompt,
        for_generation=True,
        truncation=is_bounded_length(max_length),
        padding=True,
        max_length=max_length,
    )


def build_chat_row_processor(
    tokenizer: PreTrainedTokenizer,
    max_length: int,
    conversation_field: str,
    system_prompt: str | None = None,
    model_supports_system_role: bool = True,
    add_generation_prompt: bool = False,
    interleaved_thinking: bool = False,
    tools_field: str | None = None,
    reasoning_effort_field: str | None = None,
    *,
    eos_token_ids: frozenset[int],
) -> Callable[[dict[str, Any]], dict[str, Any]]:
    """A row map that chat-templates and tokenizes; a row over ``max_length`` becomes the typed rejection row.
    ``eos_token_ids`` are the model's terminators, which decide whether a training row's last turn is closed."""
    none_example = build_rejection_row(tokenizer, truncation=True, padding=False, max_length=max_length)
    knobs = {
        "conversation_field": conversation_field,
        "system_prompt": system_prompt,
        "model_supports_system_role": model_supports_system_role,
        "interleaved_thinking": interleaved_thinking,
        "tools_field": tools_field,
        "reasoning_effort_field": reasoning_effort_field,
    }
    # Partials: the map's cache key reads a partial's bound arguments and skips a dict a closure captures.
    render_prompt = functools.partial(
        render_row_conversation, tokenizer=tokenizer, add_generation_prompt=True, **knobs
    )
    tokenize_row = functools.partial(tokenize_training_row, tokenizer=tokenizer, eos_token_ids=eos_token_ids, **knobs)

    def process_row(row: dict[str, Any]) -> dict[str, Any]:
        if add_generation_prompt:
            # Generation prompts must not end with a tokenizer-appended turn terminator (Zaya-style).
            tokenized = tokenize_rendered(
                tokenizer, render_prompt(row), for_generation=True, truncation=False, padding=False
            )
        else:
            tokenized = tokenize_row(row)
        if len(tokenized["input_ids"]) > max_length:
            return none_example.copy()
        return tokenized

    return process_row


def _supports_native_bfd_prefix(tokenizer: PreTrainedTokenizer) -> bool:
    """Only the stock HF scalar encoder, with no ID-rewriting postprocessor or stochastic BPE."""
    cls = type(tokenizer)
    if not issubclass(cls, PreTrainedTokenizerFast) or tokenizer.split_special_tokens:
        return False
    hooks = (
        "__call__",
        "_encode_plus",
        "_convert_encoding",
        "_get_padding_truncation_strategies",
        "set_truncation_and_padding",
        "_switch_to_input_mode",
    )
    if any(
        name in vars(tokenizer) or getattr(cls, name, None) is not getattr(PreTrainedTokenizerFast, name, None)
        for name in hooks
    ):
        return False
    backend = tokenizer.backend_tokenizer
    if getattr(backend.model, "dropout", None):
        return False
    post = backend.post_processor
    if isinstance(post, TemplateProcessing):
        # Transformers can rebuild a vanilla tokenizer's postprocessor as the identity template "$A:0".
        return json.loads(post.__getstate__())["single"] == [{"Sequence": {"id": "A", "type_id": 0}}]
    return post is None or isinstance(post, ByteLevel)


def build_text_row_processor(
    tokenizer: PreTrainedTokenizer,
    max_length: int,
    text_field: str = "text",
    append_eos: bool = True,
    truncate: bool = True,
    *,
    compact_mask: bool = False,
    before_bfd: bool = False,
) -> Callable[[dict[str, Any]], dict[str, Any]]:
    """Unpacked documents reserve an EOS slot; BFD keeps the prefix of the document with EOS already appended."""
    eos_id = tokenizer.eos_token_id if append_eos else None
    before_bfd = before_bfd and compact_mask and not truncate and _supports_native_bfd_prefix(tokenizer)
    if before_bfd:
        # Truncation is mutable engine state. The caller may reuse this tokenizer for a non-BFD map.
        tokenizer = deepcopy(tokenizer)
        backend = tokenizer.backend_tokenizer
        backend.no_padding()
        backend.enable_truncation(max_length=max_length, direction="right")

    def process_row(row: dict[str, Any]) -> dict[str, Any]:
        text = row.get(text_field)
        if not isinstance(text, str) or not text:
            return {"input_ids": [0], "keep": False} if compact_mask else build_rejection_row()
        if before_bfd:
            ids = tokenizer.backend_tokenizer.encode_batch_fast([text], add_special_tokens=False)[0].ids
            if eos_id is not None and len(ids) < max_length:
                ids.append(eos_id)
            return {"input_ids": ids, "keep": bool(ids)}
        ids = tokenizer(text, add_special_tokens=False, truncation=False)["input_ids"]
        # An at/over-limit unpacked document, unlike a BFD prefix, keeps its EOS.
        if truncate:
            cap = max_length - 1 if eos_id is not None else max_length
            if len(ids) > cap:
                ids = ids[:cap]
        if eos_id is not None:
            ids = ids + [eos_id]
        if compact_mask:
            return {"input_ids": ids, "keep": bool(ids)}
        return {"input_ids": ids, "attention_mask": [1] * len(ids)}

    return process_row
