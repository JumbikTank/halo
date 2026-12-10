"""Offline GRPO's measured recompute skip: one fully checkpointed micro-step measures each layer's recompute, the plan
orders the layers by recompute time saved per byte and fits as many as the device budget takes at the world's largest
micro-batch, and a skipped layer's step keeps the loss and gradients of the checkpointed one. On the CPU through a fake
allocator reading and span, as the CUDA ones are the only inputs that differ."""

import itertools
from typing import cast

import pytest
import torch
from accelerate import Accelerator
from transformers import LlamaConfig, LlamaForCausalLM

from halo.callbacks.gradient_checkpointing_plan import MemoryReader
from halo.data.collators.offline_grpo import OfflineGRPODataCollatorWithPadding
from halo.models.gradient_checkpointing_plan import DENSE_BUDGET_FRACTION, EP_BUDGET_FRACTION, plan_layers
from halo.trainers.grpo.offline import recompute_skip
from halo.trainers.grpo.offline.recompute_skip import ACTIVATION_MARGIN, RecomputeSkip, resolve_skip_plan
from halo.trainers.grpo.offline.trainer import OfflineGRPOTrainer
from tests.common.length_deal import single_process_accelerator

_LAYERS = 4
_TOKENS = 10
# Each fake allocator reading grows by this, so every recompute measures it.
_RECOMPUTE_BYTES = 1000
_PEAK = 10_000
# Room for two layers' keep at _TOKENS tokens, four at half that: the budget less the measured peak.
_ROOM = 2_600


class _Span:
    def stop(self) -> None:
        pass

    def milliseconds(self) -> float:
        return 1.0


def _reader() -> MemoryReader:
    counter = itertools.count(step=_RECOMPUTE_BYTES)
    return MemoryReader(
        allocated=lambda: next(counter),
        peak=lambda: _PEAK,
        reserved_peak=lambda: _PEAK,
        reset_peak=lambda: None,
        non_torch=lambda: 0,
    )


def _model() -> LlamaForCausalLM:
    torch.manual_seed(0)
    config = LlamaConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=_LAYERS,
        num_attention_heads=4,
        num_key_value_heads=2,
    )
    model = LlamaForCausalLM(config).train()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": True})
    return model


def _skip() -> RecomputeSkip:
    total = -(-(_ROOM + _PEAK) * 100 // int(DENSE_BUDGET_FRACTION * 100))
    return RecomputeSkip(expert_parallel=False, reader=_reader(), span=_Span, total_device_bytes=lambda: total)


def _step(model, skip: RecomputeSkip, tokens: int) -> tuple[torch.Tensor, dict[str, torch.Tensor], list[int]]:
    """One training micro-step through ``skip``'s scope: the loss, every gradient, and each layer's forward runs (two
    where the backward recomputes it), counted on a module inside it, as transformers checkpoints a layer's
    ``forward`` inside the layer's own hooks."""
    calls = [0] * _LAYERS
    hooks = [
        layer.input_layernorm.register_forward_pre_hook(
            lambda *_args, index=index: calls.__setitem__(index, calls[index] + 1)
        )
        for index, layer in enumerate(plan_layers(model))
    ]
    model.zero_grad(set_to_none=True)
    ids = torch.arange(tokens)[None] % 64
    with skip.scope(tokens):
        loss = model(input_ids=ids, labels=ids).loss
    loss.backward()
    for hook in hooks:
        hook.remove()
    return loss.detach(), {name: param.grad.clone() for name, param in model.named_parameters()}, calls


def test_the_plan_orders_layers_by_time_saved_per_byte_and_fits_the_room():
    plan = resolve_skip_plan(
        [100, 200, 50, 80],
        [1.0, 4.0, 1.0, 0.0],
        peak=1_000,
        reserved_peak=1_250,
        non_torch=100,
        total_device_bytes=10_000,
        expert_parallel=True,
    )
    assert plan.order == (1, 2, 0), "the layer that did not recompute saves nothing"
    assert plan.bytes_per_token == tuple(int(-(-b * ACTIVATION_MARGIN // 1)) for b in (200, 50, 100))
    assert plan.room == (int(10_000 * EP_BUDGET_FRACTION) - 100) * 1_000 // 1_250 - 1_000
    fitting = [plan.layers_fitting(tokens) for tokens in (1, 10, 20, 1_000)]
    assert fitting == sorted(fitting, reverse=True) and fitting[0] == 3 and fitting[-1] == 0


def test_a_measured_step_skips_what_fits_and_keeps_the_checkpointed_gradients():
    reference_loss, reference_grads, reference_calls = _step(_model(), RecomputeSkip(expert_parallel=False), _TOKENS)
    assert reference_calls == [2] * _LAYERS, "every layer recomputes under reentrant checkpointing"

    model, skip = _model(), _skip()
    stock_funcs = [layer._gradient_checkpointing_func for layer in plan_layers(model)]
    with skip.measuring(model):
        measured_loss, _, measured_calls = _step(model, skip, _TOKENS)
    assert measured_calls == [2] * _LAYERS, "the measured step runs fully checkpointed"
    assert [layer._gradient_checkpointing_func for layer in plan_layers(model)] == stock_funcs
    assert skip.plan is not None and skip.plan.order == tuple(range(_LAYERS))

    loss, grads, calls = _step(model, skip, _TOKENS)
    assert calls == [1, 1, 2, 2], "two layers' keep fits the room at this size"
    assert all(layer.gradient_checkpointing for layer in plan_layers(model)), "the scope restores every flag"
    assert torch.equal(loss, reference_loss) and torch.equal(measured_loss, reference_loss)
    assert grads.keys() == reference_grads.keys()
    for name, reference in reference_grads.items():
        assert torch.equal(grads[name], reference), name

    _, _, calls = _step(model, skip, _TOKENS // 2)
    assert calls == [1] * _LAYERS, "a smaller micro-batch fits every layer"


def test_the_world_largest_micro_batch_decides(monkeypatch):
    """Every rank takes the plan at the world's MAX tokens, so a short rank checkpoints what its peers do."""
    model, skip = _model(), _skip()
    with skip.measuring(model):
        _step(model, skip, _TOKENS)
    monkeypatch.setattr(recompute_skip, "rank_max", lambda values: [max(values[0], 4 * _TOKENS)])
    _, _, calls = _step(model, skip, _TOKENS // 2)
    assert calls == [2] * _LAYERS


@pytest.mark.parametrize("global_step", [0, 1])
def test_the_measurement_waits_for_the_optimizers_state(global_step):
    """Step 1 allocates the optimizer's state after its backward, so the first measured micro-step is step 2's."""
    skip = RecomputeSkip(expert_parallel=True)
    assert skip.wants_measurement(global_step) is (global_step >= 1)


def _scorer(model, skip: RecomputeSkip | None) -> OfflineGRPOTrainer:
    """The trainer's packed scoring surface over ``model``, past a constructor that loads data and a distributed
    setup."""
    scorer = object.__new__(OfflineGRPOTrainer)
    scorer.model = model
    scorer.accelerator = cast(Accelerator, single_process_accelerator())
    scorer.temperature = 1.0
    scorer._use_chunked_grpo_logprobs = True
    scorer._packs_microbatches = True
    scorer._recompute_skip = skip
    return scorer


def _rows() -> dict[str, torch.Tensor]:
    generator = torch.Generator().manual_seed(1)
    features = []
    for row, (prompt, completion) in enumerate(((5, 3), (4, 6), (7, 2))):
        ids = torch.randint(3, 64, (prompt + completion,), generator=generator)
        features.append(
            {
                "prompt_input_ids": ids[:prompt].tolist(),
                "completion_input_ids": ids[prompt:].tolist(),
                "group_id": row,
                "group_size": 1,
                "advantage": 1.0,
            }
        )
    return OfflineGRPODataCollatorWithPadding(pad_token_id=0)(features)


def _scored_step(scorer: OfflineGRPOTrainer, rows: dict) -> tuple[dict[str, torch.Tensor], list[int]]:
    """The packed scorer's log-probs, backward through their sum: every gradient and each layer's forward runs."""
    model = scorer.model
    calls = [0] * _LAYERS
    hooks = [
        layer.input_layernorm.register_forward_pre_hook(
            lambda *_args, index=index: calls.__setitem__(index, calls[index] + 1)
        )
        for index, layer in enumerate(plan_layers(model))
    ]
    model.zero_grad(set_to_none=True)
    scorer._get_per_token_logps(model, *OfflineGRPOTrainer._joined_rows(rows)).sum().backward()
    for hook in hooks:
        hook.remove()
    return {name: param.grad.clone() for name, param in model.named_parameters()}, calls


def test_the_packed_scorer_measures_then_skips_through_its_scope():
    """The trainer's packed forward enters the skip's scope: measured fully checkpointed, then with the layers the
    plan fits uncheckpointed, at the gradients of the checkpointed forward."""
    rows = _rows()
    reference, reference_calls = _scored_step(_scorer(_model(), None), rows)
    assert reference_calls == [2] * _LAYERS

    skip = _skip()
    scorer = _scorer(_model(), skip)
    with skip.measuring(scorer.model):
        _, measured_calls = _scored_step(scorer, rows)
    assert measured_calls == [2] * _LAYERS
    skipped = skip.plan.layers_fitting(skip._measured_tokens)
    assert 0 < skipped < _LAYERS, "the premise: the room takes some layers, not all"

    grads, calls = _scored_step(scorer, rows)
    assert calls == [1] * skipped + [2] * (_LAYERS - skipped)
    assert grads.keys() == reference.keys()
    for name, expected in reference.items():
        assert torch.equal(grads[name], expected), name
