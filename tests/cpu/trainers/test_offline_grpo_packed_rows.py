#!/usr/bin/env python
"""Offline GRPO's packed chunked scorer on Mistral 4, whose llama-4 query scale steps inside these rows: a collated
batch's rows forwarded as one packed row, each restarting at position 0, give the completion log-probs and every
GRPO-loss gradient of the per-row path, which forwards each row alone. Float64 through one float64 reference flash
kernel on both sides (the dense one per row, the varlen one packed), so reordered sums stay far below the tolerance
while a crossed row or a scale read at a packed position does not. The gate packs only where the forward stays the
same."""

import itertools
import types
from typing import cast

import pytest
import torch
from accelerate import Accelerator
from transformers import modeling_flash_attention_utils as flash_utils
from transformers.models.mistral4.modeling_mistral4 import get_llama_4_attn_scale

from halo.data.collators.offline_grpo import OfflineGRPODataCollatorWithPadding
from halo.trainers.grpo.logprob_scoring import rows_forward_densely
from halo.trainers.grpo.objective.offline_loss import offline_loss, offline_token_objective
from halo.trainers.grpo.offline.offline_rules import packed_rows_refusal, packed_rows_refusal_before_load
from halo.trainers.grpo.offline.trainer import OfflineGRPOTrainer
from tests.common.length_deal import single_process_accelerator
from tests.common.offline_grpo import MISTRAL4_SCALE_STEP, MISTRAL4_STEPPED_ROPE, ROW_POSITION_FAMILIES
from tests.common.packed_flash_varlen import set_attn_implementation
from tests.common.tiny_models import TINY_DENSE_FAMILIES, TINY_MOE_FAMILIES, TINY_MOE_VLM_FAMILIES, tiny_family_model

PAD = 0
VOCAB = 512
FLASH = "flash_attention_2"
# At the default 0.02 init a crossed row moves log-probs too little to stand out; 0.1 puts it orders above rounding.
INIT_RANGE = 0.1
# (prompt, completion) per row. Rows 0, 1 and 4 run past the scale's step at position 32, row 1 inside its completion;
# row 4 has no completion, so it scores one masked position.
LENGTHS = ((40, 6), (9, 30), (3, 1), (25, 12), (50, 0), (7, 9))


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


def _model():
    torch.manual_seed(0)
    model = tiny_family_model(
        TINY_MOE_FAMILIES["mistral4"],
        overrides={"rope_parameters": MISTRAL4_STEPPED_ROPE, "initializer_range": INIT_RANGE, "vocab_size": VOCAB},
    )
    set_attn_implementation(model.config, FLASH)
    # torch._grouped_mm takes no float64.
    model.config._experts_implementation = "eager"
    return model.double().train()


def _batch(changed_row: int | None = None) -> dict[str, torch.Tensor]:
    """Seeded rows; ``changed_row`` gets other tokens at the same lengths."""
    generator = torch.Generator().manual_seed(1)
    features = []
    for row, (prompt, completion) in enumerate(LENGTHS):
        ids = torch.randint(3, VOCAB, (prompt + completion,), generator=generator)
        if row == changed_row:
            ids = (ids + 1 - 3) % (VOCAB - 3) + 3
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


def _scorer(model, *, packs: bool) -> OfflineGRPOTrainer:
    """The trainer's scoring surface over ``model``, past a constructor that loads data and a distributed setup."""
    scorer = object.__new__(OfflineGRPOTrainer)
    scorer.model = model
    scorer.accelerator = cast(Accelerator, single_process_accelerator())
    scorer.temperature = 1.0
    scorer._use_chunked_grpo_logprobs = True
    scorer._packs_microbatches = packs
    return scorer


def _logps(model, batch, *, packs: bool) -> torch.Tensor:
    return _scorer(model, packs=packs)._get_per_token_logps(model, *OfflineGRPOTrainer._joined_rows(batch))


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


def test_the_packed_row_scores_and_trains_as_each_row_alone(reference_flash):
    model = _model()
    batch = _batch()
    calls: list[dict] = []
    model.model.register_forward_pre_hook(lambda _module, _args, kwargs: calls.append(kwargs), with_kwargs=True)
    alone = _logps(model, batch, packs=False)
    assert len(calls) == len(LENGTHS), "the premise: the per-row path forwards each row alone"
    calls.clear()
    packed = _logps(model, batch, packs=True)
    assert len(calls) == 1, f"the rows must reach the backbone as one packed call, got {len(calls)}"
    positions = calls[0]["position_ids"]
    assert calls[0]["cu_seq_lens_q"].tolist() == [0, *itertools.accumulate(p + c for p, c in LENGTHS)]
    scale = get_llama_4_attn_scale(positions.double(), 0.1, MISTRAL4_SCALE_STEP)
    assert positions.max() >= MISTRAL4_SCALE_STEP and scale.unique().numel() > 1, "the premise: the scale steps"

    torch.testing.assert_close(packed, alone)
    for expected, actual in zip(_gradients(model, alone, batch), _gradients(model, packed, batch), strict=True):
        if expected is None or actual is None:
            assert expected is None and actual is None
        else:
            torch.testing.assert_close(actual, expected)


def test_another_rows_tokens_leave_a_packed_row_bitwise_unchanged(reference_flash):
    """Row 0 comes first in the packed row, so every other row follows it and would read it across a lost boundary."""
    model = _model()
    with torch.no_grad():
        original = _logps(model, _batch(), packs=True)
        changed = _logps(model, _batch(changed_row=0), packs=True)
    assert not torch.equal(original[0], changed[0]), "the premise: row 0 scores its new tokens"
    assert torch.equal(original[1:], changed[1:])


def _parallelism(**modes) -> types.SimpleNamespace:
    unsplit = {"is_tp_mode": False, "is_expert_tp_mode": False, "is_cp_mode": False, "is_pp_mode": False}
    return types.SimpleNamespace(**(unsplit | modes), lowp=types.SimpleNamespace(enabled=False))


def _model_for(name: str):
    if name in ROW_POSITION_FAMILIES:
        family, overrides, _prompts, _attn = ROW_POSITION_FAMILIES[name]
        return tiny_family_model(family, overrides=overrides)
    return tiny_family_model({**TINY_DENSE_FAMILIES, **TINY_MOE_FAMILIES, **TINY_MOE_VLM_FAMILIES}[name])


FA4 = "flash_attention_4"
# The reference rows' per_device_train_batch_size.
ROWS = 8
# name: (model, attention, parallel modes, moe_balancing, a phrase of the refusal or None where it packs)
GATES = {
    "nemotron_h_fa4": ("nemotron_h", FA4, {}, "none", None),
    "nemotron_h_fa2": ("nemotron_h", FLASH, {}, "none", None),
    "mistral4": ("mistral4", FA4, {}, "bias_update_transient", None),
    # Its llama-4 scale forwards each row alone on every backend, so no padded histogram exists to keep.
    "mistral4_fa2": ("mistral4", FLASH, {}, "bias_update_transient", None),
    "mistral3": ("mistral3", FA4, {}, "bias_update_transient", None),
    "dense": ("qwen3", FLASH, {}, "auto", None),
    "moe_balanced_rows_alone": ("qwen3_moe", FA4, {}, "bias_update", None),
    "moe_balanced_padded": ("qwen3_moe", FLASH, {}, "bias_update", "pad tokens"),
    "deepseek_v4": ("deepseek_v4", FA4, {}, "none", "row index"),
    "sdpa": ("mistral4", "sdpa", {}, "none", "varlen"),
    "context_parallel": ("nemotron_h", FA4, {"is_cp_mode": True}, "none", "parallel"),
    "expert_tensor_parallel": ("mistral4", FA4, {"is_expert_tp_mode": True}, "none", "parallel"),
    "gpt_oss_sinks": ("gpt_oss", FLASH, {}, "none", "sinks"),
}


@pytest.mark.parametrize(("name", "attention", "modes", "balancing", "refusal"), list(GATES.values()), ids=list(GATES))
def test_the_gate_packs_only_where_training_stays_the_same(name, attention, modes, balancing, refusal):
    model = _model_for(name)
    set_attn_implementation(model.config, attention)
    reason = packed_rows_refusal(
        model.config,
        _parallelism(**modes),
        rows_alone=rows_forward_densely(model, ROWS),
        moe_balancing=balancing,
    )
    if refusal is None:
        assert reason is None
    else:
        assert reason is not None and refusal in reason


@pytest.mark.parametrize(
    ("name", "modes", "balancing"),
    [(name, modes, balancing) for name, attention, modes, balancing, _ in GATES.values() if attention == FLASH],
)
def test_the_verdict_before_the_load_is_the_flash_gates(name, modes, balancing):
    """Off Blackwell the script asks for a flash kernel in place of SDPA from this verdict on the checkpoint config, so
    it must admit exactly the runs the gate packs once a non-FA4 flash kernel is loaded."""
    model = _model_for(name)
    before = packed_rows_refusal_before_load(model.config, _parallelism(**modes), moe_balancing=balancing)
    set_attn_implementation(model.config, FLASH)
    rows_alone = rows_forward_densely(model, ROWS)
    after = packed_rows_refusal(model.config, _parallelism(**modes), rows_alone=rows_alone, moe_balancing=balancing)
    assert (before is None) == (after is None)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
