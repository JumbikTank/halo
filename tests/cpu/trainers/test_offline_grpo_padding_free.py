#!/usr/bin/env python
"""Offline GRPO's padding-free full-logits forward: a collated batch (left-padded prompts, right-padded completions)
scored as one flattened row, each row a document restarting at position 0 and kept apart by the flash varlen set,
gives the padded forward's completion log-probs and every GRPO-loss gradient, though the padded forward numbers a
left-padded prompt from its pad count: RoPE reads only offsets. A batch with no padding, a lone row among them, takes
the same forward. Float64 through one float64 reference flash kernel on both sides, so the shifted positions and
reordered sums stay far below the tolerance while a crossed row does not. The gate keeps the padded forward wherever a
flattened row would change it."""

import itertools
import types
from typing import cast

import pytest
import torch
from transformers import modeling_flash_attention_utils as flash_utils

from halo.data.collators.offline_grpo import OfflineGRPODataCollatorWithPadding
from halo.models.segment_markers import flattened_document_positions
from halo.trainers.grpo.objective.offline_loss import offline_loss, offline_token_objective
from halo.trainers.grpo.offline.offline_rules import padded_attn_for_flattened_rows, padded_rows_refusal
from halo.trainers.grpo.offline.trainer import OfflineGRPOTrainer
from tests.common.offline_grpo import ROW_POSITION_FAMILIES
from tests.common.packed_flash_varlen import set_attn_implementation
from tests.common.tiny_models import TINY_DENSE_FAMILIES, TINY_MOE_FAMILIES, tiny_family_model

PAD = 0
FLASH = "flash_attention_2"
# At the default 0.02 init a crossed row moves log-probs too little to stand out; 0.1 puts it orders above rounding.
INIT_RANGE = 0.1
# (prompt, completion) lengths per row. Muse Glimmer's tiny sliding window of 3 binds in every row.
BATCHES = {
    "ragged": ((5, 9), (12, 3), (2, 6), (7, 1)),
    "one_row_unpadded": ((12, 9), (4, 2), (9, 5)),
    "empty_completion": ((6, 4), (3, 0), (10, 7)),
    "no_padding": ((6, 4), (6, 4)),
    "lone_row": ((7, 5),),
}


def _attend(q, k, v, softmax_scale, causal, window_size, softcap):
    k, v = (x.repeat_interleave(q.shape[1] // x.shape[1], dim=1) for x in (k, v))
    scores = torch.einsum("qhd,khd->hqk", q, k) * (softmax_scale or q.shape[-1] ** -0.5)
    if softcap:
        scores = softcap * torch.tanh(scores / softcap)
    offset = torch.arange(q.shape[0])[:, None] - torch.arange(k.shape[0])[None, :]
    allowed = offset >= 0 if causal else torch.ones_like(offset, dtype=torch.bool)
    if window_size[0] >= 0:
        allowed &= offset <= window_size[0]
    return torch.einsum("hqk,khd->qhd", scores.masked_fill(~allowed, float("-inf")).softmax(-1), v)


def _varlen(
    q,
    k,
    v,
    cu_seqlens_q,
    cu_seqlens_k,
    max_seqlen_q,
    max_seqlen_k,
    softmax_scale=None,
    causal=False,
    window_size=(-1, -1),
    softcap=0.0,
):
    bounds = itertools.pairwise(cu_seqlens_q.tolist())
    return torch.cat([_attend(q[a:b], k[a:b], v[a:b], softmax_scale, causal, window_size, softcap) for a, b in bounds])


def _dense(q, k, v, softmax_scale=None, causal=False, window_size=(-1, -1), softcap=0.0):
    return torch.stack(
        [_attend(*row, softmax_scale, causal, window_size, softcap) for row in zip(q, k, v, strict=False)]
    )


@pytest.fixture
def reference_flash(monkeypatch):
    """The float64 kernels where transformers binds its loaded flash ones, restored after the test."""
    bound = {
        "_loaded_implementation": FLASH,
        "_flash_fn": _dense,
        "_flash_varlen_fn": _varlen,
        "_flash_with_kvcache_fn": None,
        "_pad_fn": flash_utils._pad_input,
        "_unpad_fn": flash_utils._unpad_input,
        "_process_flash_kwargs_fn": flash_utils._lazy_define_process_function(_varlen),
    }
    for name, value in bound.items():
        monkeypatch.setattr(flash_utils, name, value)


def _float64_rope(self, x, position_ids):
    freqs = position_ids[..., None].double() * self.inv_freq.double()
    emb = torch.cat((freqs, freqs), dim=-1)
    return (emb.cos() * self.attention_scaling).to(x.dtype), (emb.sin() * self.attention_scaling).to(x.dtype)


def _model(family: str):
    """transformers rounds RoPE angles to float32 whatever the model dtype, so the padded forward's shifted positions
    would round apart from the flattened row's; in float64, as in exact arithmetic, only the offsets ``i - j`` count."""
    torch.manual_seed(0)
    model = tiny_family_model(TINY_DENSE_FAMILIES[family], overrides={"initializer_range": INIT_RANGE})
    set_attn_implementation(model.config, FLASH)
    rotary = model.get_decoder().rotary_emb
    rotary.forward = types.MethodType(_float64_rope, rotary)
    return model.double().train()


def _batch(lengths, changed_row: int | None = None) -> dict[str, torch.Tensor]:
    """Seeded rows; ``changed_row`` gets other tokens at the same lengths."""
    generator = torch.Generator().manual_seed(1)
    features = []
    for row, (prompt, completion) in enumerate(lengths):
        ids = torch.randint(0, 1024, (prompt + completion,), generator=generator)
        if row == changed_row:
            ids = (ids + 1) % 1024
        features.append(
            {
                "prompt_input_ids": ids[:prompt].tolist(),
                "completion_input_ids": ids[prompt:].tolist(),
                "group_id": row // 2,
                "group_size": 2,
                "advantage": (-1.0) ** row * (row + 1) / 4,
            }
        )
    return OfflineGRPODataCollatorWithPadding(pad_token_id=PAD)(features)


def _logps(model, batch, *, flattens: bool) -> torch.Tensor:
    scorer = types.SimpleNamespace(_scores_full_logits=True, _padded_rows_reason=None if flattens else "padded")
    return OfflineGRPOTrainer._get_per_token_logps(
        cast(OfflineGRPOTrainer, scorer), model, *OfflineGRPOTrainer._joined_rows(batch)
    )


def _gradients(model, logps, batch) -> list[torch.Tensor | None]:
    per_token_loss, _ = offline_token_objective(
        logps, logps, batch["advantage"].double(), policy_gradient_formulation="reinforce"
    )
    loss = offline_loss(
        per_token_loss,
        batch["completion_attention_mask"],
        batch["group_size"],
        loss_type="dapo",
        max_completion_length=None,
    )
    return list(torch.autograd.grad(loss, list(model.parameters()), allow_unused=True))


@pytest.mark.parametrize("lengths", list(BATCHES.values()), ids=list(BATCHES))
@pytest.mark.parametrize("family", ["qwen3", "muse_glimmer"])
def test_the_flattened_row_scores_and_trains_as_the_padded_batch(reference_flash, family, lengths):
    model = _model(family)
    batch = _batch(lengths)
    forwards = []
    model.register_forward_pre_hook(lambda _module, _args, kwargs: forwards.append(kwargs), with_kwargs=True)
    padded = _logps(model, batch, flattens=False)
    flat = _logps(model, batch, flattens=True)

    _, attention_mask, _ = OfflineGRPOTrainer._joined_rows(batch)
    assert forwards[0].get("position_ids") is None, "the padded forward numbers each row's columns itself"
    positions = forwards[1]["position_ids"]
    assert torch.equal(positions, flattened_document_positions(attention_mask)), "a document does not restart at 0"
    # A lone document too: without the set, transformers' flash path checks the row in every layer, a sync each.
    cu_seq_lens = forwards[1].get("cu_seq_lens_q")
    assert cu_seq_lens is not None and cu_seq_lens.tolist() == [0, *attention_mask.sum(dim=1).cumsum(0).tolist()]
    if len(set(lengths)) > 1:
        assert int(attention_mask[:, 0].sum()) < len(lengths), "the premise: some prompt is left-padded"

    scored = batch["completion_attention_mask"].bool()
    torch.testing.assert_close(flat[scored], padded[scored])
    assert not flat[~scored].any(), "a masked completion slot carries a score"
    for expected, actual in zip(_gradients(model, padded, batch), _gradients(model, flat, batch), strict=True):
        if expected is None or actual is None:
            assert expected is None and actual is None
        else:
            torch.testing.assert_close(actual, expected)


@pytest.mark.parametrize("family", ["qwen3", "muse_glimmer"])
def test_another_rows_tokens_leave_a_flattened_row_bitwise_unchanged(reference_flash, family):
    """Row 0 is first in the flattened row, so every other row follows it and would read it across a lost boundary."""
    model = _model(family)
    lengths = BATCHES["ragged"]
    with torch.no_grad():
        original = _logps(model, _batch(lengths), flattens=True)
        changed = _logps(model, _batch(lengths, changed_row=0), flattens=True)
    assert not torch.equal(original[0], changed[0]), "the premise: row 0 scores its new tokens"
    assert torch.equal(original[1:], changed[1:])


def _parallelism(**modes) -> types.SimpleNamespace:
    unsplit = {"is_tp_mode": False, "is_expert_tp_mode": False, "is_cp_mode": False, "is_pp_mode": False}
    return types.SimpleNamespace(**(unsplit | modes), lowp=types.SimpleNamespace(enabled=False))


def _config(name: str):
    if name in ROW_POSITION_FAMILIES:
        family, overrides, _prompts, _attn = ROW_POSITION_FAMILIES[name]
        return tiny_family_model(family, overrides=overrides).config
    return tiny_family_model({**TINY_DENSE_FAMILIES, **TINY_MOE_FAMILIES}[name]).config


# name: (model, attention, parallel modes, a phrase of the refusal or None where it flattens)
GATES = {
    "dense": ("qwen3", FLASH, {}, None),
    "composite": ("muse_glimmer", FLASH, {}, None),
    "moe": ("qwen3_moe", FLASH, {}, "routed experts"),
    "sdpa": ("qwen3", "sdpa", {}, "varlen"),
    "row_positions": ("mistral4", FLASH, {}, "row index"),
    "segment_markers": ("qwen3_5", FLASH, {}, "sequence mixers"),
    "context_parallel": ("qwen3", FLASH, {"is_cp_mode": True}, "parallel"),
}


@pytest.mark.parametrize(("name", "attention", "modes", "refusal"), list(GATES.values()), ids=list(GATES))
def test_the_gate_flattens_only_where_the_forward_stays_the_same(name, attention, modes, refusal):
    config = _config(name)
    set_attn_implementation(config, attention)
    reason = padded_rows_refusal(config, _parallelism(**modes))
    if refusal is None:
        assert reason is None
    else:
        assert reason is not None and refusal in reason


# name: (model, requested, pinned, parallel modes, full logits, the attention asked for at load)
REQUESTS = {
    "hopper_flattens": ("qwen3", "sdpa", None, {}, True, None),
    "composite_flattens": ("muse_glimmer", "sdpa", None, {}, True, None),
    "moe_stays_padded": ("qwen3_moe", "sdpa", None, {}, True, "sdpa"),
    "row_positions_stay_padded": ("mistral4", "sdpa", None, {}, True, "sdpa"),
    "segment_markers_stay_padded": ("qwen3_5", "sdpa", None, {}, True, "sdpa"),
    "context_parallel_stays": ("qwen3", "sdpa", None, {"is_cp_mode": True}, True, "sdpa"),
    "chunked_scorer_stays": ("qwen3", "sdpa", None, {}, False, "sdpa"),
    "pinned_sdpa_stays": ("qwen3", "sdpa", "sdpa", {}, True, "sdpa"),
    "blackwell_default_kept": ("qwen3", None, None, {}, True, None),
    "fa2_kept": ("qwen3", FLASH, None, {}, True, FLASH),
}


@pytest.mark.parametrize(
    ("name", "requested", "pinned", "modes", "full_logits", "asked"), list(REQUESTS.values()), ids=list(REQUESTS)
)
def test_sdpa_gives_way_to_flash_only_where_the_rows_would_flatten(name, requested, pinned, modes, full_logits, asked):
    """Off Blackwell the padded-batch default is SDPA, which reads no varlen set; a run the gate would flatten but for
    that asks for the loader's flash pick, and every run the gate keeps padded keeps SDPA."""
    parallelism = _parallelism(**modes)
    config = _config(name)
    assert padded_attn_for_flattened_rows(requested, pinned, config, parallelism, full_logits=full_logits) == asked
    if asked is None and requested == "sdpa":
        set_attn_implementation(config, FLASH)
        assert padded_rows_refusal(config, parallelism) is None


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
