# Modified by the team led by @JumbikTank for the Halo Competition.
# Based on https://github.com/solumos/halo/tree/cc42248d627152444a484ddd8d44ee8c0ae2875a
# Adapted the terminal linear skip to Halo’s reentrant checkpoint policy.
"""The terminal projections a reentrant checkpoint's recompute runs without their forward GEMM: the recompute reads
none of its outputs' values, only their graph, so a bias-free ``nn.Linear`` whose output reaches the layer's output
through value-blind ops saves its input and weight and returns uninitialized memory. Gradients are bit-for-bit the
GEMM's. After solumos/halo@cc42248d (``halo/models/recompute_terminal.py``: ``SkipFwdLinear``)."""

from __future__ import annotations

import contextlib
import functools
import types
from collections.abc import Callable, Iterator

import torch
import torch.nn as nn
import torch.nn.modules.module as module_hooks
from torch.autograd.function import once_differentiable

from halo.env import env_flag
from halo.models.gradient_checkpointing import active_recompute_scope, patch_layer_forward

RECOMPUTE_TERMINAL_ENV = "HALO_RECOMPUTE_TERMINAL"
# Forward hooks that read no output in a recompute: FSDP2's (they hook the output's backward, not its value) and
# transformers' output capturing (inactive outside the model forward that collects, so in every backward).
_VALUE_BLIND_HOOK_MODULES = ("torch.distributed.", "halo.distributed.fsdp", "transformers.utils.output_capturing")
# On a layer class whose forward runs under the skips: the function naming its terminal modules.
_TERMINALS_ATTR = "_halo_recompute_terminals"


class SkipFwdLinear(torch.autograd.Function):
    """``F.linear(x, weight)`` without bias whose forward output nothing reads: no GEMM forward, and the backward of
    the ``mm`` a contiguous ``x`` folds to, ``dx = g @ W`` and ``dW = gᵀ @ x``, the products and operand layouts
    autograd's own ``MmBackward`` takes."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        ctx.save_for_backward(x if ctx.needs_input_grad[1] else None, weight)
        ctx.x_shape = x.shape
        return x.new_empty((*x.shape[:-1], weight.shape[0]))

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_output: torch.Tensor):
        x, weight = ctx.saved_tensors
        with torch.autocast(grad_output.device.type, enabled=False):
            grad_2d = grad_output.reshape(-1, weight.shape[0])
            grad_x = grad_2d.mm(weight).view(ctx.x_shape) if ctx.needs_input_grad[0] else None
            grad_weight = grad_2d.t().mm(x.reshape(-1, x.shape[-1])) if ctx.needs_input_grad[1] else None
        return grad_x, grad_weight


def recompute_discards_outputs() -> bool:
    """Whether the running forward is a reentrant checkpoint's recompute, whose outputs' values nothing reads, with the
    skips on (``HALO_RECOMPUTE_TERMINAL``, default on)."""
    scope = active_recompute_scope()
    return (
        scope is not None
        and scope.is_recompute
        and scope.reentrant
        and torch.is_grad_enabled()
        and not torch.compiler.is_compiling()
        and env_flag(RECOMPUTE_TERMINAL_ENV, default=True)
    )


def _hook_reads_no_output(hook: Callable) -> bool:
    function = getattr(hook, "func", hook)  # a functools.partial
    return (getattr(function, "__module__", None) or "").startswith(_VALUE_BLIND_HOOK_MODULES)


def _reads_no_output(module: nn.Module) -> bool:
    return all(_hook_reads_no_output(hook) for hook in module._forward_hooks.values())


def _skips_gemm(module: nn.Module) -> bool:
    """A bias-free ``nn.Linear`` on its class's forward: the one call :class:`SkipFwdLinear` reproduces."""
    return type(module) is nn.Linear and module.bias is None and "forward" not in vars(module)


def _matches_linear(weight: torch.Tensor, x: torch.Tensor) -> bool:
    """Whether ``F.linear(x, weight)`` runs one ``mm`` on these very operands: no dtype cast (autocast's included),
    no tensor subclass, and leading dimensions that fold without a copy."""
    device_type = x.device.type
    return (
        type(x) is torch.Tensor
        and type(weight.data) is torch.Tensor
        and x.dim() >= 2
        and x.dtype == weight.dtype
        and x.is_contiguous()
        and not (torch.is_autocast_enabled(device_type) and torch.get_autocast_dtype(device_type) != x.dtype)
    )


def _discarded_linear_forward(self: nn.Linear, x: torch.Tensor) -> torch.Tensor:
    """The forward :func:`discarded_outputs` installs on a terminal ``nn.Linear``. A checkpoint nested inside the layer
    runs its own scope, where the output is read, so the skip holds only in the scope that registered it."""
    scope = active_recompute_scope()
    if scope is not None and id(self) in scope.discarded and _matches_linear(self.weight, x):
        return SkipFwdLinear.apply(x, self.weight)
    return nn.Linear.forward(self, x)


@contextlib.contextmanager
def discarded_outputs(*modules: nn.Module | None) -> Iterator[None]:
    """Within a reentrant checkpoint's recompute, ``modules`` are those whose outputs reach the checkpointed layer's
    output through ops that read no value (an add, a view): each bias-free ``nn.Linear`` among them skips its GEMM.
    Nothing is skipped when a forward hook on any of them, or a global one, could read an output."""
    present = [module for module in modules if module is not None]
    if (
        not recompute_discards_outputs()
        or module_hooks._global_forward_hooks
        or not all(_reads_no_output(module) for module in present)
    ):
        yield
        return
    scope = active_recompute_scope()
    linears = [module for module in present if _skips_gemm(module)]
    for linear in linears:
        linear.forward = types.MethodType(_discarded_linear_forward, linear)
        scope.discarded.add(id(linear))
    try:
        yield
    finally:
        for linear in linears:
            del linear.forward
            scope.discarded.discard(id(linear))


def patch_terminal_skips(layer_class: type[nn.Module], terminals: Callable[[nn.Module], tuple]) -> None:
    """Run ``layer_class``'s forward under :func:`discarded_outputs` of ``terminals(layer)``, the modules whose outputs
    only value-blind ops carry to the layer's output. Idempotent."""
    if vars(layer_class).get(_TERMINALS_ATTR) is not None:
        return
    forward = layer_class.forward

    @functools.wraps(forward)
    def with_terminal_skips(self, *args, **kwargs):
        with discarded_outputs(*terminals(self)):
            return forward(self, *args, **kwargs)

    setattr(layer_class, _TERMINALS_ATTR, terminals)
    patch_layer_forward(layer_class, with_terminal_skips)
