# Modified by the team led by @JumbikTank for the Halo Competition.
# Based on https://github.com/solumos/halo/tree/cc42248d627152444a484ddd8d44ee8c0ae2875a
# Adapted the expert-parallel memory budget to a step-local skip plan.
"""Which checkpointed decoder layers offline GRPO's packed scorer runs uncheckpointed: measured on one fully
checkpointed micro-step after the first optimizer step (per layer, what its recompute allocates and how long it takes,
as EP layers keep what routing sends them), then per packed micro-batch the layers saving the most recompute time per
byte, as many as the world's largest micro-batch fits into the device budget. Loss and gradients are the checkpointed
step's on deterministic kernels."""

from __future__ import annotations

import logging
import math
from collections.abc import Callable, Iterator
from contextlib import AbstractContextManager, contextmanager, nullcontext
from dataclasses import dataclass

import torch
from transformers.modeling_layers import GradientCheckpointingLayer

from halo.callbacks.gradient_checkpointing_plan import (
    CUDA_MEMORY,
    MemoryReader,
    StepMemoryProbe,
    step_memory_across_ranks,
)
from halo.distributed.expert_parallel.moe_layer.layer import named_ep_layers
from halo.models.gradient_checkpointing_plan import EP_BUDGET_FRACTION, StepMemory, plan_budget_bytes, plan_layers
from halo.runtime.consensus import rank_max
from halo.runtime.ranks import is_global_main_process

logger = logging.getLogger(__name__)

# On the measured bytes a dense, Mamba or attention layer keeps per token, which a micro-batch's tokens fix: the
# allocator rounds, and a document's split moves the saved shapes a little.
ACTIVATION_MARGIN = 1.25
# On the measured bytes an expert-parallel MoE layer keeps per token: its experts keep what routing sends the rank,
# which moves from micro-batch to micro-batch. A dropless DeepEP dispatch bounds a rank's received (token, expert) pairs
# only by every pair of its EP group, ``ep_group_size`` times the measured share (8x on the ep8 row), which would price
# every expert layer out of the plan, and Nemotron-H's config declares no capacity factor to bound it tighter. So a
# constant: ACTIVATION_MARGIN's rounding times room for the busiest rank's routed pairs to run 28% past the measured
# micro-step's busiest rank (1.25 x 1.28 = 1.6).
ROUTED_ACTIVATION_MARGIN = 1.6
# solumos' expert-parallel budget (solumos/halo@cc42248d, resolve_adaptive_budget_bytes): a reserve of the larger of
# 10 GiB and 8% of the device, plus 35% of the step's measured swing, and a 15% fragmentation allowance on the room it
# adds over the measured peak.
_EP_RESERVE_FLOOR_BYTES = 10 * 2**30
_EP_RESERVE_FRACTION = 0.08
_EP_SWING_MARGIN = 0.35
_EP_FRAGMENTATION = 1.15


def skip_budget_bytes(step: StepMemory, total_device_bytes: int, ep_group_size: int) -> int:
    """The allocated peak the skipped layers may raise the world's step to. Off expert parallelism, and wherever it is
    larger, the checkpointing plan's (:func:`plan_budget_bytes`); under it solumos' formula: the static bytes (the peak
    less the step's swing: weights, gradients, optimizer state) take no EP haircut, the device keeps the reserve, and
    the allocator's cached overhead (reserved less allocated peak) comes off in bytes rather than as a ratio."""
    if step.peak <= 0 or total_device_bytes <= 0:
        return 0
    base = plan_budget_bytes(step, total_device_bytes, ep_group_size)
    if ep_group_size <= 1:
        return base
    swing = max(
        step.layer_recompute_bytes,
        abs(step.backward_peak - step.head_phase_peak),
        max(0, step.peak - step.head_phase_peak),
    )
    reserve = max(_EP_RESERVE_FLOOR_BYTES, int(total_device_bytes * _EP_RESERVE_FRACTION))
    reserve += math.ceil(swing * _EP_SWING_MARGIN)
    static = min(total_device_bytes, max(0, step.peak - swing))
    usable = min(total_device_bytes - reserve, static + int((total_device_bytes - static) * EP_BUDGET_FRACTION))
    share = max(int(total_device_bytes * EP_BUDGET_FRACTION), usable) - step.non_torch_bytes
    if share <= 0:
        return base
    available = share - max(0, step.reserved_peak - step.peak)
    if available <= step.peak:
        return max(base, available)
    return max(base, step.peak + int((available - step.peak) / _EP_FRAGMENTATION))


class _CudaSpan:
    """A recompute's device time, read after the step's one synchronization."""

    def __init__(self):
        self._start = torch.cuda.Event(enable_timing=True)
        self._end = torch.cuda.Event(enable_timing=True)
        self._start.record()

    def stop(self) -> None:
        self._end.record()

    def milliseconds(self) -> float:
        return self._start.elapsed_time(self._end)


@dataclass(frozen=True)
class SkipPlan:
    """World-agreed. ``order`` names plan layers, the most recompute time saved per byte first, ``bytes_per_token``
    each one's keep in that order (its margin included), and ``room`` the bytes they may add to the measured step's
    peak. ``baseline_per_token`` is what the fully checkpointed step itself grew per token over the bytes held when it
    started (checkpoint inputs, EP replay buffers): a micro-batch past ``measured_tokens`` charges it first."""

    order: tuple[int, ...]
    bytes_per_token: tuple[int, ...]
    room: int
    baseline_per_token: int = 0
    measured_tokens: int = 0

    def layers_fitting(self, tokens: int) -> int:
        """How many layers of ``order`` a forward of ``tokens`` tokens on the busiest rank runs uncheckpointed."""
        total = self.baseline_per_token * max(tokens - self.measured_tokens, 0)
        if total > self.room:
            return 0
        for count, per_token in enumerate(self.bytes_per_token):
            total += per_token * tokens
            if total > self.room:
                return count
        return len(self.order)


def resolve_skip_plan(
    bytes_per_token: list[int],
    milliseconds: list[float],
    *,
    room: int,
    routed: frozenset[int] = frozenset(),
    baseline_per_token: int = 0,
    measured_tokens: int = 0,
) -> SkipPlan:
    """From the world's reading, each value its worst rank's: per plan layer, what its recompute kept per measured
    token and how long it ran. A layer that did not recompute saves nothing and takes no place. The ``routed`` layers,
    whose keep moves with routing, take :data:`ROUTED_ACTIVATION_MARGIN`, the rest :data:`ACTIVATION_MARGIN`; the
    larger keep also orders them later per time saved."""
    keep = [
        math.ceil(nbytes * (ROUTED_ACTIVATION_MARGIN if index in routed else ACTIVATION_MARGIN))
        for index, nbytes in enumerate(bytes_per_token)
    ]
    order = sorted(
        (index for index, time in enumerate(milliseconds) if time > 0),
        key=lambda index: (-milliseconds[index] / max(keep[index], 1), index),
    )
    return SkipPlan(
        tuple(order),
        tuple(keep[index] for index in order),
        room,
        math.ceil(baseline_per_token * ACTIVATION_MARGIN),
        measured_tokens,
    )


class RecomputeSkip:
    """COLLECTIVE in :meth:`measuring` and, once measured, in every :meth:`scope`: every rank of the world calls them
    at the same micro-steps, as a rank replaying a layer its peers do not would issue an expert-parallel or FSDP
    collective they never join."""

    def __init__(
        self,
        *,
        ep_group_size: int,
        reader: MemoryReader = CUDA_MEMORY,
        span: Callable[[], object] = _CudaSpan,
        total_device_bytes: Callable[[], int] = lambda: (
            torch.cuda.get_device_properties(torch.cuda.current_device()).total_memory
        ),
    ):
        self._ep_group_size = ep_group_size
        self._reader = reader
        self._span = span
        self._total_device_bytes = total_device_bytes
        self._layers: list[GradientCheckpointingLayer] = []
        self._plan: SkipPlan | None = None
        self._measured = False
        self._probe: StepMemoryProbe | None = None
        self._measured_tokens = 0

    @property
    def plan(self) -> SkipPlan | None:
        return self._plan

    def wants_measurement(self, global_step: int) -> bool:
        """The first micro-step after the first optimizer step, which allocates the optimizer's state lazily."""
        return not self._measured and global_step >= 1

    @contextmanager
    def measuring(self, model: torch.nn.Module) -> Iterator[None]:
        """Around one training micro-step (forward and backward), fully checkpointed, through the checkpointing plan's
        probe; then the world agrees the plan. A layer left uncheckpointed never recomputes, so it is never skipped."""
        self._measured = True
        self._layers = plan_layers(model)
        # What the step held before its forward: its peak at the first recompute (no gradient allocated yet) less
        # this, per token, is what the checkpointed forward itself grows with its tokens.
        static = self._reader.allocated()
        self._probe = StepMemoryProbe(model, self._reader, self._span)
        try:
            yield
        finally:
            probe, self._probe = self._probe, None
            reading = probe.close()
        self._plan = self._agree(probe.layer_recomputes, reading, static)

    def scope(self, tokens: int) -> AbstractContextManager:
        """Around a packed training forward of ``tokens`` tokens on this rank."""
        if self._probe is not None:
            self._measured_tokens += tokens
            return nullcontext()
        if self._plan is None:
            return nullcontext()
        count = self._plan.layers_fitting(rank_max([tokens])[0])
        return _checkpointing_off([self._layers[index] for index in self._plan.order[:count]])

    def _agree(
        self, recomputes: dict[int, tuple[int, object]], reading: StepMemory | None, static: int
    ) -> SkipPlan | None:
        """COLLECTIVE, two all-reduces. The first is the checkpointing plan's (:func:`step_memory_across_ranks`), where
        a rank that recomputed nothing reads zeros; the budget is :func:`skip_budget_bytes` of it, and what the
        skipped layers keep adds to the measured peak, which already holds the gradients and the optimizer's state. In
        the second each layer's bytes per measured token, its time and the checkpointed step's own growth per token
        take the world MAX, the device size and the measured tokens the MIN, so every rank resolves the same plan and a
        larger micro-batch charges the growth from the smallest measured one. Under expert parallelism a layer holding
        an EP MoE layer is priced as routed (:data:`ROUTED_ACTIVATION_MARGIN`); every rank holds the same layers."""
        if recomputes and torch.cuda.is_available():
            torch.cuda.synchronize()
        local = reading or StepMemory(0, 0, 0, 0, 0, 0, 0)
        world = step_memory_across_ranks(local)
        if world.layer_recompute_bytes <= 0:
            return None
        tokens = max(self._measured_tokens, 1)
        layers = len(self._layers)
        measured = [recomputes.get(index) for index in range(layers)]
        reduced = rank_max(
            [
                *(0 if entry is None else math.ceil(entry[0] / tokens) for entry in measured),
                *(0 if entry is None else math.ceil(entry[1].milliseconds() * 1000) for entry in measured),
                -self._total_device_bytes(),
                math.ceil(max(local.head_phase_peak - static, 0) / tokens),
                -tokens,
            ]
        )
        negative_total, baseline, negative_tokens = reduced[2 * layers :]
        routed = frozenset(
            index for index, layer in enumerate(self._layers) if self._ep_group_size > 1 and named_ep_layers(layer)
        )
        plan = resolve_skip_plan(
            reduced[:layers],
            [microseconds / 1000 for microseconds in reduced[layers : 2 * layers]],
            room=max(skip_budget_bytes(world, -negative_total, self._ep_group_size) - world.peak, 0),
            routed=routed,
            baseline_per_token=baseline,
            measured_tokens=-negative_tokens,
        )
        if is_global_main_process():
            gib = 2**30
            logger.info(
                f"Offline GRPO recompute skip: {len(plan.order)} layers recomputed at {tokens} tokens on rank 0; at "
                f"that size {plan.layers_fitting(tokens)} run uncheckpointed, in {plan.room / gib:.2f} GiB of room "
                f"over the measured peak of {world.peak / gib:.2f} GiB (every layer would keep "
                f"{sum(plan.bytes_per_token) * tokens / gib:.2f} GiB with margin)."
            )
        return plan


@contextmanager
def _checkpointing_off(layers: list[GradientCheckpointingLayer]) -> Iterator[None]:
    """``layers`` uncheckpointed for the scope, then each flag restored: a forward inside keeps those layers'
    activations, so its backward, whenever it runs, recomputes none of them."""
    flags = [layer.gradient_checkpointing for layer in layers]
    try:
        for layer in layers:
            layer.gradient_checkpointing = False
        yield
    finally:
        for layer, flag in zip(layers, flags, strict=True):
            layer.gradient_checkpointing = flag
