"""Offline GRPO's measured recompute skip: one fully checkpointed micro-step measures each layer's recompute, the plan
orders the layers by recompute time saved per byte and fits as many as the device budget takes at the world's largest
micro-batch, and a skipped layer's step keeps the loss and gradients of the checkpointed one. On the CPU through a fake
allocator reading and span, as the CUDA ones are the only inputs that differ."""

import itertools
import types
from typing import cast

import pytest
import torch
from accelerate import Accelerator
from transformers import LlamaConfig, LlamaForCausalLM

from halo.callbacks.gradient_checkpointing_plan import MemoryReader
from halo.data.collators.offline_grpo import OfflineGRPODataCollatorWithPadding
from halo.distributed.expert_parallel.moe_layer.layer import EPMoELayerBase
from halo.models.gradient_checkpointing_plan import (
    DENSE_BUDGET_FRACTION,
    EP_BUDGET_FRACTION,
    StepMemory,
    plan_budget_bytes,
    plan_layers,
)
from halo.trainers.grpo.offline import recompute_skip
from halo.trainers.grpo.offline.recompute_skip import (
    ACTIVATION_MARGIN,
    ROUTED_ACTIVATION_MARGIN,
    RecomputeSkip,
    resolve_skip_plan,
    skip_budget_bytes,
)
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
    return RecomputeSkip(ep_group_size=1, reader=_reader(), span=_Span, total_device_bytes=lambda: total)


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
    plan = resolve_skip_plan([100, 200, 50, 80], [1.0, 4.0, 1.0, 0.0], room=4_920)
    assert plan.order == (1, 2, 0), "the layer that did not recompute saves nothing"
    assert plan.bytes_per_token == tuple(int(-(-b * ACTIVATION_MARGIN // 1)) for b in (200, 50, 100))
    fitting = [plan.layers_fitting(tokens) for tokens in (1, 10, 20, 1_000)]
    assert fitting == sorted(fitting, reverse=True) and fitting[0] == 3 and fitting[-1] == 0


def test_a_measured_step_skips_what_fits_and_keeps_the_checkpointed_gradients():
    reference_loss, reference_grads, reference_calls = _step(_model(), RecomputeSkip(ep_group_size=1), _TOKENS)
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
    skip = RecomputeSkip(ep_group_size=8)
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


@pytest.mark.parametrize("layers_checkpointed", [True, False])
def test_the_skip_applies_where_ep_installed_the_checkpointing(monkeypatch, layers_checkpointed):
    """Under EP the trainer installs the scoped checkpointing itself and clears ``args.gradient_checkpointing``, so
    transformers' Trainer reinstalls nothing: the layers' flags, not the argument, say the forward recomputes."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    model = _model()
    if not layers_checkpointed:
        model.gradient_checkpointing_disable()
    trainer = _scorer(model, None)
    trainer.args = types.SimpleNamespace(
        gradient_checkpointing=False,
        gradient_checkpointing_kwargs={"use_reentrant": True},
        torch_compile=False,
        skip_fitting_recompute=True,
    )
    trainer.callback_handler = types.SimpleNamespace(callbacks=[])
    trainer.parallelism_config = types.SimpleNamespace(ep_group_size=8)
    skip = trainer._resolve_recompute_skip()
    assert isinstance(skip, RecomputeSkip) is layers_checkpointed


def test_a_micro_batch_past_the_measured_one_charges_the_checkpointed_growth_first():
    """The measured peak holds the checkpoint inputs and replay buffers of the measured tokens only; a larger
    micro-batch grows them too, before any skipped layer's keep."""
    plain = resolve_skip_plan([10, 10, 10], [1.0, 1.0, 1.0], room=7_500)
    charged = resolve_skip_plan([10, 10, 10], [1.0, 1.0, 1.0], room=7_500, baseline_per_token=40, measured_tokens=100)
    assert charged.layers_fitting(100) == plain.layers_fitting(100), "no growth at the measured size"
    assert charged.layers_fitting(200) < plain.layers_fitting(200)


def test_routed_layers_are_priced_past_the_dense_margin_and_ordered_after_equal_dense_ones():
    """Equal measured keep and time: the Mamba/attention layers (0, 2) keep the dense margin, the expert ones (1, 3)
    the routed one, so their larger keep also puts them later per time saved."""
    plan = resolve_skip_plan([100] * 4, [1.0] * 4, room=10**9, routed=frozenset({1, 3}))
    assert plan.order == (0, 2, 1, 3)
    assert plan.bytes_per_token == (125, 125, 160, 160)
    assert ROUTED_ACTIVATION_MARGIN > ACTIVATION_MARGIN


def test_a_routing_skew_past_the_dense_margin_fits_in_the_routed_plan():
    """Four expert layers measured at 100 B/token at 100 tokens; the next micro-batch routes the busiest rank 1.5x the
    pairs the measured one did. The dense margin fits three layers whose skewed keep (45,000 B) overruns the room; the
    routed margin fits two, which the skew keeps inside it."""
    tokens, room, skew = 100, 40_000, 1.5
    dense = resolve_skip_plan([100] * 4, [1.0] * 4, room=room)
    routed = resolve_skip_plan([100] * 4, [1.0] * 4, room=room, routed=frozenset(range(4)))
    assert (dense.layers_fitting(tokens), routed.layers_fitting(tokens)) == (3, 2)
    assert dense.layers_fitting(tokens) * 100 * skew * tokens > room
    assert routed.layers_fitting(tokens) * 100 * skew * tokens <= room


class _EPStandIn(EPMoELayerBase):
    """An EP MoE layer by type around a dense MLP: what the plan reads is the layer's class, not its dispatch."""

    def __init__(self, mlp: torch.nn.Module):
        torch.nn.Module.__init__(self)
        self.mlp = mlp

    def forward(self, hidden_states: torch.Tensor, **kwargs) -> torch.Tensor:
        return self.mlp(hidden_states)


def _measured_keep(ep_group_size: int) -> dict[int, int]:
    model = _model()
    for index in (1, 3):
        layer = plan_layers(model)[index]
        layer.mlp = _EPStandIn(layer.mlp)
    skip = RecomputeSkip(ep_group_size=ep_group_size, reader=_reader(), span=_Span, total_device_bytes=lambda: _H200)
    with skip.measuring(model):
        _step(model, skip, _TOKENS)
    return dict(zip(skip.plan.order, skip.plan.bytes_per_token, strict=True))


def test_the_measured_plan_prices_ep_layers_as_routed_only_under_expert_parallelism():
    """Off EP a rank runs every expert on its own tokens, so an MoE layer keeps what its tokens fix."""
    alone, ep8 = _measured_keep(1), _measured_keep(8)
    assert [ep8[index] > alone[index] for index in range(_LAYERS)] == [False, True, False, True]
    assert ep8[0] == alone[0] and ep8[2] == alone[2]


_GIB = 2**30
# One H200 (torch reports 140 GiB) at the row's measured head: peak 36.9 GiB allocated, of it 11.9 GiB grown over the
# forward-phase peak (the backward's gradients and recompute), 44 GiB reserved, 5 GiB outside the allocator.
_H200 = 140 * _GIB


def _h200_step(**overrides) -> StepMemory:
    fields = {
        "peak": round(36.9 * _GIB),
        "head_phase_peak": 25 * _GIB,
        "backward_peak": round(36.9 * _GIB),
        "layer_recompute_bytes": round(0.8 * _GIB),
        "layer_input_bytes": 64 << 20,
        "reserved_peak": 44 * _GIB,
        "non_torch_bytes": 5 * _GIB,
    }
    return StepMemory(**(fields | overrides))


def test_the_ep_budget_takes_no_haircut_on_the_static_bytes():
    """solumos' arithmetic, worked by hand: swing 11.9 GiB, reserve max(10, 0.08 x 140) + 0.35 x 11.9 = 15.37 GiB,
    static 25.0 GiB, usable min(140 - 15.37, 25.0 + 0.75 x 115.0) = 111.25 GiB, net of 5 GiB outside the allocator
    106.25, of 7.1 GiB cached overhead 99.15; past the peak 62.25 GiB at 1/1.15, so 36.9 + 54.13 = 91.03 GiB against
    the checkpointing plan's (105 - 5) x 36.9 / 44 = 83.86 GiB."""
    step = _h200_step()
    assert skip_budget_bytes(step, _H200, 8) / _GIB == pytest.approx(91.03, abs=0.01)
    assert plan_budget_bytes(step, _H200, 8) / _GIB == pytest.approx(83.86, abs=0.01)


def test_off_expert_parallelism_the_budget_is_the_checkpointing_plans():
    step = _h200_step()
    assert skip_budget_bytes(step, _H200, 1) == plan_budget_bytes(step, _H200, 1)


def test_a_step_with_no_room_past_its_reserve_keeps_the_plans_budget():
    """A peak near the device: what solumos' formula leaves is under the plan's, which stands."""
    step = _h200_step(peak=120 * _GIB, backward_peak=120 * _GIB, reserved_peak=130 * _GIB)
    assert skip_budget_bytes(step, _H200, 8) == plan_budget_bytes(step, _H200, 8)


@pytest.mark.parametrize("peak_gib", [10, 37, 60, 90, 115])
@pytest.mark.parametrize("swing_gib", [0.5, 12, 40])
@pytest.mark.parametrize("overhead_gib", [0, 7, 20])
@pytest.mark.parametrize("non_torch_gib", [2, 6])
def test_the_ep_budget_never_spends_the_reserve(peak_gib, swing_gib, overhead_gib, non_torch_gib):
    """What the device would hold at the budget (the allocated peak, the allocator's cached overhead, a 15% fragment
    of the added room, the bytes outside the allocator) leaves free at least 10 GiB or the plan's 25%, whichever is
    less, wherever the formula lifts the budget past the plan's."""
    peak = peak_gib * _GIB
    swing = min(round(swing_gib * _GIB), peak)
    step = _h200_step(
        peak=peak,
        head_phase_peak=peak - swing,
        backward_peak=peak,
        layer_recompute_bytes=min(round(0.8 * _GIB), peak),
        reserved_peak=peak + overhead_gib * _GIB,
        non_torch_bytes=non_torch_gib * _GIB,
    )
    budget, plan = skip_budget_bytes(step, _H200, 8), plan_budget_bytes(step, _H200, 8)
    assert budget >= plan
    if budget > max(plan, peak):
        held = budget + 0.15 * (budget - peak) + (overhead_gib + non_torch_gib) * _GIB
        assert held <= _H200 - min(10 * _GIB, (1 - EP_BUDGET_FRACTION) * _H200) + 1


def test_the_measured_plan_takes_the_ep_budget():
    """Under expert parallelism the room over the measured peak is :func:`skip_budget_bytes`'s: on the H200 step more
    than 5 GiB over the checkpointing plan's."""
    peak, reserved, outside = round(36.9 * _GIB), 44 * _GIB, 5 * _GIB
    counter = itertools.count(step=_RECOMPUTE_BYTES)
    reader = MemoryReader(
        allocated=lambda: next(counter),
        peak=lambda: peak,
        reserved_peak=lambda: reserved,
        reset_peak=lambda: None,
        non_torch=lambda: outside,
    )
    model, skip = _model(), RecomputeSkip(ep_group_size=8, reader=reader, span=_Span, total_device_bytes=lambda: _H200)
    with skip.measuring(model):
        _step(model, skip, _TOKENS)
    measured = StepMemory(peak, peak, peak, _RECOMPUTE_BYTES, 0, reserved, outside)
    # The world reading carries the reserved peak as a ratio to the peak, rounded.
    assert skip.plan.room == pytest.approx(skip_budget_bytes(measured, _H200, 8) - peak, abs=2**20)
    assert skip.plan.room > plan_budget_bytes(measured, _H200, 8) - peak + 5 * _GIB


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
