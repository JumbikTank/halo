"""Skip the recompute of a model's trailing checkpointed layers while their activations fit, from measured peaks.
Only the flags move, between the forward's start and its return; the backward recomputes the layers that ran
checkpointed, as before. Skipping a recompute runs the same kernels on the same values."""

from __future__ import annotations

import contextlib
import logging
from collections.abc import Iterator
from dataclasses import dataclass

import torch
import torch.nn as nn

from halo.models.gradient_checkpointing_plan import CUDA_MEMORY, MemoryReader, allocated_budget_bytes

logger = logging.getLogger(__name__)

# Fully checkpointed forwards at a length before the probe: the first compiles and allocates lazily.
WARM_FORWARDS = 2
# Rounds that widen the tail after the probe, with the margin each puts on the per-call price it read.
WIDEN_MARGINS = (1.25, 1.1)
# The device share the planned reserved peak may fill, past the memory outside the allocator. Above the
# checkpointing plan's, which predicts its peak, where every tail here is a measured one.
BUDGET_FRACTION = 0.9


@dataclass
class _Length:
    """What the budget read at one micro-batch length; ``peak`` and ``reserved_peak`` are its latest reading."""

    forwards: int = 0
    base_peak: int | None = None
    static: int = 0
    call_bytes: float | None = None
    rounds: int = 0
    tail: int = 0
    peak: int = 0
    reserved_peak: int = 0


class TrailingRecomputeBudget:
    """``layers`` in call order, each with its calls per forward (a looped layer runs once per pass and keeps one
    activation set per call), on a device of ``total_device_bytes``. The tail grows from the last layer.

    A layer that runs unchecked keeps its activations from its forward to its backward instead of recomputing them.
    The peaks come from the steps themselves, one micro-batch length at a time: the first forwards at a length run
    fully checkpointed and give the base peak, the next one leaves the last layer unchecked and prices a layer call,
    and the two after it widen the unchecked tail to what the budget holds, each from the latest reading. The tail then
    stays, so the steps after the warm-up all run the same layers. A length the budget has no reading for runs fully
    checkpointed."""

    def __init__(
        self, layers: list[nn.Module], calls: list[int], total_device_bytes: int, reader: MemoryReader = CUDA_MEMORY
    ):
        self.layers = layers
        self.calls = calls
        self.total_device_bytes = total_device_bytes
        self.reader = reader
        self.lengths: dict[int, _Length] = {}

    def _budget(self, length: _Length) -> int:
        """The allocated peak a step at ``length`` may reach, at its latest reading's reserved-to-allocated ratio."""
        return allocated_budget_bytes(
            self.total_device_bytes, BUDGET_FRACTION, self.reader.non_torch(), length.peak, length.reserved_peak
        )

    def _tail_calls(self, tail: int) -> int:
        return sum(self.calls[len(self.calls) - tail :]) if tail else 0

    def _widest_tail(self, length: _Length, margin: float) -> int:
        budget = self._budget(length)
        tail = 0
        while tail < len(self.layers):
            calls = self._tail_calls(tail + 1)
            if length.base_peak + calls * length.call_bytes * margin > budget:
                break
            tail += 1
        return tail

    def plan(self, tokens: int) -> int:
        """Layers, counted from the last, that this forward runs unchecked."""
        length = self.lengths.setdefault(tokens, _Length())
        if length.forwards < WARM_FORWARDS or length.base_peak is None:
            return 0
        if length.call_bytes is None:
            # One layer's activations are at most what the checkpointed step added over its static memory, as its
            # backward recomputes one layer at a time: the probe runs only where that much more still fits.
            bound = (length.base_peak - length.static) * self._tail_calls(1)
            return 1 if length.base_peak + bound <= self._budget(length) else 0
        if length.rounds < len(WIDEN_MARGINS):
            return self._widest_tail(length, WIDEN_MARGINS[length.rounds])
        return length.tail

    def _record(self, tokens: int, tail: int, static: int) -> None:
        length = self.lengths[tokens]
        peak = length.peak = self.reader.peak()
        length.reserved_peak = self.reader.reserved_peak()
        length.forwards += 1
        if tail == 0:
            if length.call_bytes is None:
                length.base_peak, length.static = peak, static
            return
        added = peak - length.base_peak
        if length.call_bytes is None:
            # A tail under the step's own peak adds nothing yet: price it at the bound the probe ran under.
            length.call_bytes = (
                added / self._tail_calls(tail) if added > 0 else float(length.base_peak - length.static)
            )
            return
        if added > 0:
            length.call_bytes = added / self._tail_calls(tail)
        length.rounds += 1
        # The last round's tail stays if its peak fit; else the widest the reading allows.
        budget = self._budget(length)
        length.tail = tail if peak <= budget else self._widest_tail(length, 1.0)
        if length.rounds == len(WIDEN_MARGINS):
            logger.info(
                f"Recompute budget at {tokens} tokens: the last {length.tail} of {len(self.layers)} layers "
                f"({self._tail_calls(length.tail)} calls) run unchecked; checkpointed peak "
                f"{length.base_peak / 2**30:.1f} GiB, {length.call_bytes / 2**30:.2f} GiB a call, last peak "
                f"{peak / 2**30:.1f} GiB ({length.reserved_peak / 2**30:.1f} GiB reserved) of a "
                f"{budget / 2**30:.1f} GiB budget"
            )

    @contextlib.contextmanager
    def forward(self, tokens: int, anchor: torch.Tensor) -> Iterator[None]:
        """The forward's layer flags for ``tokens``; ``anchor``'s gradient, the backward's last, reads its peak."""
        tail = self.plan(tokens)
        static = self.reader.allocated()
        if anchor.requires_grad:
            self.reader.reset_peak()
            anchor.register_hook(lambda grad: self._record(tokens, tail, static))
        unchecked = self.layers[len(self.layers) - tail :] if tail else []
        flags = [layer.gradient_checkpointing for layer in unchecked]
        try:
            for layer in unchecked:
                layer.gradient_checkpointing = False
            yield
        finally:
            for layer, flag in zip(unchecked, flags, strict=True):
                layer.gradient_checkpointing = flag
