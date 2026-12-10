"""Which checkpointed decoder layers offline GRPO's packed scorer runs uncheckpointed. The first training micro-step
after the first optimizer step runs fully checkpointed and measures, per layer, what its backward recompute allocates
and how long it takes. From then on each packed micro-batch uncheckpoints the layers that save the most recompute time
per byte, as many as the world's largest micro-batch fits into the device budget. Only whether a layer's forward runs
again in the backward changes: the loss and every gradient are the checkpointed step's on deterministic kernels.

Measured rather than counted, as an expert-parallel layer keeps what its rank's routing receives, a hybrid stack mixes
layers of unlike widths, and the kernels choose what they save."""

from __future__ import annotations

import functools
import logging
import math
from collections.abc import Callable, Iterator
from contextlib import AbstractContextManager, contextmanager, nullcontext
from dataclasses import dataclass

import torch
import torch.utils.checkpoint
from transformers.modeling_layers import GradientCheckpointingLayer

from halo.callbacks.gradient_checkpointing_plan import CUDA_MEMORY, RESERVED_RATIO_SCALE, MemoryReader
from halo.models.gradient_checkpointing import in_backward_pass
from halo.models.gradient_checkpointing_plan import DENSE_BUDGET_FRACTION, EP_BUDGET_FRACTION, plan_layers
from halo.runtime.consensus import rank_max
from halo.runtime.ranks import is_global_main_process

logger = logging.getLogger(__name__)

# On the measured bytes a layer keeps per token: a rank's expert layers keep what routing sends it, which moves from
# micro-batch to micro-batch, and the allocator rounds.
ACTIVATION_MARGIN = 1.25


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
class LayerRecompute:
    """One layer's measured recompute on this rank: what it left allocated (its uncheckpointed saved set and output)
    and its device time."""

    nbytes: int
    milliseconds: float


@dataclass(frozen=True)
class SkipPlan:
    """World-agreed. ``order`` names plan layers, the most recompute time saved per byte first, ``bytes_per_token``
    each one's keep in that order (margin included), and ``room`` the bytes they may add to the measured step's
    peak."""

    order: tuple[int, ...]
    bytes_per_token: tuple[int, ...]
    room: int

    def layers_fitting(self, tokens: int) -> int:
        """How many layers of ``order`` a forward of ``tokens`` tokens on the busiest rank runs uncheckpointed."""
        total = 0
        for count, per_token in enumerate(self.bytes_per_token):
            total += per_token * tokens
            if total > self.room:
                return count
        return len(self.order)


def resolve_skip_plan(
    bytes_per_token: list[int],
    milliseconds: list[float],
    *,
    peak: int,
    reserved_peak: int,
    non_torch: int,
    total_device_bytes: int,
    expert_parallel: bool,
) -> SkipPlan:
    """From the world's reading, each value its worst rank's: per plan layer, what its recompute kept per measured
    token and how long it ran. The budget is the checkpointing plan's (:func:`plan_budget_bytes`), and what the skipped
    layers keep adds to the measured peak, which already holds the gradients and the optimizer's state. A layer that
    did not recompute saves nothing and takes no place."""
    fraction = EP_BUDGET_FRACTION if expert_parallel else DENSE_BUDGET_FRACTION
    budget = (int(total_device_bytes * fraction) - non_torch) * peak // max(reserved_peak, peak, 1)
    keep = [math.ceil(nbytes * ACTIVATION_MARGIN) for nbytes in bytes_per_token]
    order = sorted(
        (index for index, time in enumerate(milliseconds) if time > 0),
        key=lambda index: (-milliseconds[index] / max(keep[index], 1), index),
    )
    return SkipPlan(tuple(order), tuple(keep[index] for index in order), max(budget - peak, 0))


class RecomputeProbe:
    """One micro-step's per-layer recompute, from a wrapper on each plan layer's checkpoint function: transformers
    checkpoints a layer's ``forward`` inside its module hooks, so only that function runs again in the backward. Early
    stop is off for the step, so a non-reentrant recompute runs to its layer's end."""

    def __init__(self, layers: list[GradientCheckpointingLayer], reader: MemoryReader, span: Callable[[], object]):
        self._reader = reader
        self._span = span
        self._recomputes: dict[int, tuple[int, object]] = {}
        self._checkpoint_funcs = {layer: layer._gradient_checkpointing_func for layer in layers}
        for index, (layer, checkpoint) in enumerate(self._checkpoint_funcs.items()):
            layer._gradient_checkpointing_func = self._measuring(index, checkpoint)
        self._early_stop = torch.utils.checkpoint.set_checkpoint_early_stop(False)
        self._early_stop.__enter__()
        reader.reset_peak()

    def close(self) -> list[LayerRecompute]:
        """Restore the checkpoint functions; per plan layer, its recompute (zero for a layer that did not recompute)."""
        for layer, checkpoint in self._checkpoint_funcs.items():
            layer._gradient_checkpointing_func = checkpoint
        self._early_stop.__exit__(None, None, None)
        if self._recomputes and torch.cuda.is_available():
            torch.cuda.synchronize()
        recomputes = []
        for index in range(len(self._checkpoint_funcs)):
            entry = self._recomputes.get(index)
            recomputes.append(
                LayerRecompute(0, 0.0) if entry is None else LayerRecompute(entry[0], entry[1].milliseconds())
            )
        return recomputes

    def _measuring(self, index: int, checkpoint: Callable) -> Callable:
        """``functools.wraps`` keeps the scoped marker and the ``__wrapped__`` chain to the installed ``partial``."""

        @functools.wraps(checkpoint)
        def measuring(function: Callable, *args, **kwargs):
            return checkpoint(functools.partial(self._measure, index, function), *args, **kwargs)

        return measuring

    def _measure(self, index: int, function: Callable, *args, **kwargs):
        if not in_backward_pass():
            return function(*args, **kwargs)
        start = self._reader.allocated()
        span = self._span()
        output = function(*args, **kwargs)
        span.stop()
        self._recomputes[index] = (self._reader.allocated() - start, span)
        return output


class RecomputeSkip:
    """COLLECTIVE in :meth:`measuring` and, once measured, in every :meth:`scope`: every rank of the world calls them
    at the same micro-steps, as a rank replaying a layer its peers do not would issue an expert-parallel or FSDP
    collective they never join."""

    def __init__(
        self,
        *,
        expert_parallel: bool,
        reader: MemoryReader = CUDA_MEMORY,
        span: Callable[[], object] = _CudaSpan,
        total_device_bytes: Callable[[], int] = lambda: torch.cuda.get_device_properties(
            torch.cuda.current_device()
        ).total_memory,
    ):
        self._expert_parallel = expert_parallel
        self._reader = reader
        self._span = span
        self._total_device_bytes = total_device_bytes
        self._layers: list[GradientCheckpointingLayer] = []
        self._plan: SkipPlan | None = None
        self._measured = False
        self._probe: RecomputeProbe | None = None
        self._measured_tokens = 0

    @property
    def plan(self) -> SkipPlan | None:
        return self._plan

    def wants_measurement(self, global_step: int) -> bool:
        """The first micro-step after the first optimizer step, which allocates the optimizer's state lazily."""
        return not self._measured and global_step >= 1

    @contextmanager
    def measuring(self, model: torch.nn.Module) -> Iterator[None]:
        """Around one training micro-step (forward and backward), fully checkpointed; then the world agrees the plan."""
        self._measured = True
        self._layers = [layer for layer in plan_layers(model) if layer.gradient_checkpointing]
        self._probe = RecomputeProbe(self._layers, self._reader, self._span)
        try:
            yield
        finally:
            probe, self._probe = self._probe, None
            recomputes = probe.close()
        self._plan = self._agree(recomputes)

    def scope(self, tokens: int) -> AbstractContextManager:
        """Around a packed training forward of ``tokens`` tokens on this rank."""
        if self._probe is not None:
            self._measured_tokens += tokens
            return nullcontext()
        if self._plan is None:
            return nullcontext()
        count = self._plan.layers_fitting(rank_max([tokens])[0])
        return _checkpointing_off([self._layers[index] for index in self._plan.order[:count]])

    def _agree(self, recomputes: list[LayerRecompute]) -> SkipPlan | None:
        """COLLECTIVE, one all-reduce: each layer's bytes per measured token, its time, every peak and the bytes
        outside the allocator take the world MAX, the device size the MIN, so every rank resolves the same plan."""
        tokens = max(self._measured_tokens, 1)
        peak = self._reader.peak()
        ratio = -(-self._reader.reserved_peak() * RESERVED_RATIO_SCALE // max(peak, 1))
        layers = len(recomputes)
        world = rank_max(
            [
                *(math.ceil(r.nbytes / tokens) for r in recomputes),
                *(math.ceil(r.milliseconds * 1000) for r in recomputes),
                peak,
                ratio,
                self._reader.non_torch(),
                -self._total_device_bytes(),
                int(any(r.nbytes > 0 for r in recomputes)),
            ]
        )
        if not world[-1]:
            return None
        world_peak, world_ratio, non_torch, negative_total = world[2 * layers : 2 * layers + 4]
        plan = resolve_skip_plan(
            world[:layers],
            [microseconds / 1000 for microseconds in world[layers : 2 * layers]],
            peak=world_peak,
            reserved_peak=-(-world_peak * world_ratio // RESERVED_RATIO_SCALE),
            non_torch=non_torch,
            total_device_bytes=-negative_total,
            expert_parallel=self._expert_parallel,
        )
        if is_global_main_process():
            gib = 2**30
            logger.info(
                f"Offline GRPO recompute skip: measured {layers} checkpointed layers at {tokens} tokens on rank 0; at "
                f"that size {plan.layers_fitting(tokens)} run uncheckpointed, in {plan.room / gib:.2f} GiB of room "
                f"over the measured peak of {world_peak / gib:.2f} GiB (every layer would keep "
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
