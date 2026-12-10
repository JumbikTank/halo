"""The trailing recompute budget: warm-up forwards fully checkpointed, a one-layer probe priced from its measured peak,
two widening rounds held to the budget, then a fixed tail; a length it has no reading for runs checkpointed; the
allocator's reserved-to-allocated ratio shrinks the budget. On a tiny Inkling-2-Mini whose budget unchecks every layer,
the steps' losses are the fully checkpointed steps' exactly and their adapter gradients to fp32 rounding; a run of
several processes keeps the budget off."""

from types import SimpleNamespace

import pytest
import torch

import halo.models.families.inkling2 as inkling2
from halo.models.gradient_checkpointing_plan import MemoryReader
from halo.models.recompute_budget import BUDGET_FRACTION, WARM_FORWARDS, TrailingRecomputeBudget
from tests.common.inkling2 import TINY_INKLING2_LOOP_TEXT
from tests.cpu.models.inkling2_mini import tiny_mini_with_lora, train_step

GIB = 2**30
TOTAL = 400 * GIB
STATIC = 50 * GIB
BASE_ACTIVATIONS = 30 * GIB
CALL_BYTES = 4 * GIB
# Layer calls in order: two plain layers, two looped three times, two plain.
CALLS = [1, 1, 3, 3, 1, 1]


class FakeDevice:
    """A step peaks at its base plus each unchecked layer call's activations; the allocator reserves
    ``reserved_ratio`` times that. ``budget`` is the device share past the memory outside the allocator."""

    def __init__(self, budget: int, call_bytes: int = CALL_BYTES, reserved_ratio: float = 1.0):
        self.layers = [SimpleNamespace(gradient_checkpointing=True) for _ in CALLS]
        self.budget, self.call_bytes, self.peak = budget, call_bytes, 0
        self.reader = MemoryReader(
            lambda: STATIC,
            lambda: self.peak,
            lambda: int(self.peak * reserved_ratio),
            lambda: None,
            lambda: int(TOTAL * BUDGET_FRACTION) - budget,
        )

    def tracker(self) -> TrailingRecomputeBudget:
        return TrailingRecomputeBudget(self.layers, CALLS, TOTAL, self.reader)

    def step(self, budget: TrailingRecomputeBudget, tokens: int = 1024) -> int:
        anchor = torch.ones(2, requires_grad=True)
        with budget.forward(tokens, anchor):
            unchecked = [i for i, layer in enumerate(self.layers) if not layer.gradient_checkpointing]
            self.peak = STATIC + BASE_ACTIVATIONS + self.call_bytes * sum(CALLS[i] for i in unchecked)
            loss = (anchor * 2).sum()
        loss.backward()
        assert all(layer.gradient_checkpointing for layer in self.layers), "the flags are restored"
        assert unchecked == list(range(len(CALLS) - len(unchecked), len(CALLS))), "the tail is trailing"
        return len(unchecked)


def _tails(device: FakeDevice, steps: int, **kwargs) -> list[int]:
    budget = device.tracker()
    return [device.step(budget, **kwargs) for _ in range(steps)]


def test_the_tail_grows_to_the_budget_and_stays():
    # 80 GiB base; the last three layers (5 calls) reach 100 GiB, the last four (8 calls) 112.
    device = FakeDevice(budget=110 * GIB)
    tails = _tails(device, 8)
    assert tails[:WARM_FORWARDS] == [0] * WARM_FORWARDS
    assert tails[WARM_FORWARDS] == 1, "the probe unchecks the last layer"
    assert tails[-1] == 3 and len(set(tails[WARM_FORWARDS + 3 :])) == 1
    assert all(STATIC + BASE_ACTIVATIONS + CALL_BYTES * sum(CALLS[len(CALLS) - t :]) <= device.budget for t in tails)


def test_everything_unchecks_when_it_all_fits():
    assert _tails(FakeDevice(budget=200 * GIB), 6)[-1] == len(CALLS)


def test_no_room_keeps_every_layer_checkpointed():
    # The probe needs room for one layer's worth of the base step's activations, here at most 30 GiB.
    assert _tails(FakeDevice(budget=100 * GIB), 6) == [0] * 6


def test_fragmentation_shrinks_the_tail():
    # At 135 GiB the whole tail (10 calls) peaks at 120 GiB allocated; reserving 1.2 times that would not fit.
    assert _tails(FakeDevice(budget=135 * GIB), 6)[-1] == len(CALLS)
    device = FakeDevice(budget=135 * GIB, reserved_ratio=1.2)
    tails = _tails(device, 6)
    assert tails[-1] == 3
    assert all(
        (STATIC + BASE_ACTIVATIONS + CALL_BYTES * sum(CALLS[len(CALLS) - t :])) * 1.2 <= device.budget for t in tails
    )


def test_a_round_that_overshoots_shrinks_the_tail():
    # The probe reads 4 GiB a call, the widening runs at a higher price: the overshooting round is cut back.
    device = FakeDevice(budget=110 * GIB)
    budget = device.tracker()
    tails = [device.step(budget) for _ in range(WARM_FORWARDS + 1)]
    device.call_bytes = 6 * GIB
    tails += [device.step(budget) for _ in range(4)]
    assert tails[-1] < max(tails)
    assert STATIC + BASE_ACTIVATIONS + 6 * GIB * sum(CALLS[len(CALLS) - tails[-1] :]) <= device.budget


def test_a_new_length_runs_checkpointed_until_read():
    device = FakeDevice(budget=200 * GIB)
    budget = device.tracker()
    assert [device.step(budget) for _ in range(6)][-1] == len(CALLS)
    assert device.step(budget, tokens=2048) == 0


def _steps(model, count: int):
    ids = torch.randint(
        0, TINY_INKLING2_LOOP_TEXT["unpadded_vocab_size"], (2, 40), generator=torch.Generator().manual_seed(1)
    )
    return [train_step(model, input_ids=ids, labels=ids) for _ in range(count)]


def _budget_on_cpu(monkeypatch) -> None:
    """The budget on the CPU, each step's peak one byte above the last: every layer fits."""
    peaks = iter(range(1, 10**6))
    reader = MemoryReader(lambda: 0, lambda: next(peaks), lambda: 0, lambda: None, lambda: 0)
    monkeypatch.setattr(inkling2, "RECOMPUTE_BUDGET_DEVICES", ("cpu",))
    monkeypatch.setattr(inkling2, "RECOMPUTE_MEMORY", reader)
    monkeypatch.setattr(inkling2, "device_total_bytes", lambda device: TOTAL)


def test_unchecked_layers_train_as_the_checkpointed_ones(monkeypatch):
    inkling2.apply_inkling2_patches()
    checkpointed = _steps(tiny_mini_with_lora(), 6)

    _budget_on_cpu(monkeypatch)
    model = tiny_mini_with_lora()
    unchecked = _steps(model, 6)
    budget = model.base_model.model.model.__dict__[inkling2._RECOMPUTE_BUDGET_ATTR]
    (length,) = budget.lengths.values()
    assert length.tail == len(budget.layers), "the last steps ran every layer unchecked"
    for (loss, grads), (want_loss, want_grads) in zip(unchecked, checkpointed, strict=True):
        assert torch.equal(loss, want_loss)
        assert grads.keys() == want_grads.keys()
        # Same values; only the order the backward sums a layer's input gradients in moves (fp32 rounding).
        for name, grad in grads.items():
            scale = want_grads[name].abs().max().item()
            torch.testing.assert_close(grad, want_grads[name], rtol=0, atol=1e-5 * scale, msg=name)


def test_a_run_of_several_processes_keeps_every_layer_checkpointed(monkeypatch):
    inkling2.apply_inkling2_patches()
    _budget_on_cpu(monkeypatch)
    monkeypatch.setattr(inkling2, "get_global_world_size", lambda: 2)
    model = tiny_mini_with_lora()
    _steps(model, 1)
    assert inkling2._RECOMPUTE_BUDGET_ATTR not in model.base_model.model.model.__dict__


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
