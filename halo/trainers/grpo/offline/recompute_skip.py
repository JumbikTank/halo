# Modified by the team led by @JumbikTank for the Halo Competition.
# Adapted from https://github.com/Droptops/halo/tree/fa9ef5eac90c31c2d958f076e59c2692f5b24df2
"""``HALO_OFFLINE_GRPO_SKIP_RECOMPUTE``: which checkpointed decoder layers an offline GRPO training forward runs
uncheckpointed, because its activations fit the device. The same kernels see the same values, so the loss and every
gradient match the checkpointed step's bitwise on deterministic kernels. Adapted from the scoped uncheckpointing in the
Qwen3 family module of Droptops' Halo fork (github.com/Droptops/halo at fa9ef5ea)."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch.distributed.tensor import DTensor
from transformers.modeling_layers import GradientCheckpointingLayer

from halo.models.attention.layout import resolve_head_dim
from halo.models.gradient_checkpointing_plan import DENSE_BUDGET_FRACTION, plan_layers
from halo.models.introspection.config_access import text_config
from halo.models.introspection.unwrapping import base_transformers_model
from halo.runtime.consensus import rank_min
from halo.runtime.ranks import is_multi_rank_run

# Margin on the counted layer activations for the per-token tensors outside the layers (the embedding and final norms,
# the head's saved vocab-wide logits: under 4% of the layers' on Muse Glimmer 30B) and the allocator's rounding.
ACTIVATION_SAFETY_FACTOR = 1.1


def saved_elements_per_token_per_layer(text_cfg) -> int | None:
    """Elements one dense decoder layer keeps per token for its backward when it is not checkpointed, in its
    activation dtype; None where the text config declares no integer ``hidden_size``, ``intermediate_size`` and
    ``num_attention_heads``. With ``h`` the hidden size, ``I`` the MLP width, ``q`` and ``kv`` the query and per-tensor
    key/value widths (heads x ``head_dim``), autograd's saved set of a sandwich-normed, output-gated layer (Muse
    Glimmer's):

    - four RMS norms that upcast, each keeping its fp32 input and its fp32 normalized product: ``16h``;
    - attention: the normed input the projections share (``h``), the fp32 copies the q/k norms take (``2q + 2kv``),
      the rotated q, k and v the kernel saves (``q + 2kv``), and the kernel output, the sigmoid gate and the gated
      product ``o_proj`` reads (``3q``);
    - MLP: the normed input (``h``), the gate and up outputs, the activation output and the product ``down_proj``
      reads (``4I``).

    ``18h + 6q + 4kv + 4I``: 33.8 hidden states on Muse Glimmer 30B. A plain pre-norm layer keeps a subset: the same
    count over Qwen3-4B's own layer (two norms of 3h, no gate) gives 33.2, the 33 measured on one B300
    (agent-docs/reference/gpu-training-theory.md, "Activations"), where this upper bound charges it 44.4."""
    hidden = getattr(text_cfg, "hidden_size", None)
    intermediate = getattr(text_cfg, "intermediate_size", None)
    heads = getattr(text_cfg, "num_attention_heads", None)
    if not (isinstance(hidden, int) and isinstance(intermediate, int) and isinstance(heads, int)):
        return None
    head_dim = resolve_head_dim(text_cfg)
    key_value_heads = getattr(text_cfg, "num_key_value_heads", None) or heads
    return 18 * hidden + 6 * heads * head_dim + 4 * key_value_heads * head_dim + 4 * intermediate


def usable_device_bytes(device: torch.device) -> tuple[int, int] | None:
    """``(usable, total)``: the driver's free bytes plus what the caching allocator holds unused. None off CUDA."""
    if device.type != "cuda":
        return None
    free, total = torch.cuda.mem_get_info(device)
    return free + torch.cuda.memory_reserved(device) - torch.cuda.memory_allocated(device), total


def fits_device(needed: int, usable: int, total: int) -> bool:
    """``needed`` bytes fit the usable ones net of the share of the device the checkpointing plan leaves free."""
    return needed <= usable - int(total * (1 - DENSE_BUDGET_FRACTION))


def local_numel(param: torch.Tensor) -> int:
    """The elements this rank stores: an FSDP2 (DTensor) parameter's shard, a plain one whole."""
    return param.to_local().numel() if isinstance(param, DTensor) else param.numel()


@dataclass(frozen=True)
class RecomputeSkipBound:
    """What an uncheckpointed training forward adds to the bytes allocated when it starts, fixed per model.

    ``activation_bytes_per_token`` covers every decoder layer (:func:`saved_elements_per_token_per_layer` at the layers'
    parameter width, the compute width or wider, times :data:`ACTIVATION_SAFETY_FACTOR`). ``gathered_bytes`` is the
    full size of every FSDP2 parameter, which the forward all-gathers and, resharding only after the backward, keeps;
    the checkpointed step holds it too, but it is not allocated when the forward starts. ``gradient_bytes`` holds each
    trainable parameter's gradient size on this rank, its shard under FSDP2, charged while the gradient is unallocated.
    """

    layers: tuple[GradientCheckpointingLayer, ...]
    device: torch.device
    activation_bytes_per_token: int
    gathered_bytes: int
    gradient_bytes: tuple[tuple[torch.nn.Parameter, int], ...]

    @classmethod
    def of(cls, model: torch.nn.Module) -> RecomputeSkipBound | None:
        """None without checkpointable text decoder layers or the dense widths the count reads."""
        layers = plan_layers(model)
        per_layer = saved_elements_per_token_per_layer(text_config(base_transformers_model(model).config))
        if not layers or per_layer is None:
            return None
        weight = next(layers[0].parameters())
        params = list(model.parameters())
        return cls(
            layers=tuple(layers),
            device=weight.device,
            activation_bytes_per_token=math.ceil(
                per_layer * len(layers) * weight.element_size() * ACTIVATION_SAFETY_FACTOR
            ),
            gathered_bytes=sum(p.numel() * p.element_size() for p in params if isinstance(p, DTensor)),
            gradient_bytes=tuple((p, local_numel(p) * p.element_size()) for p in params if p.requires_grad),
        )

    def bytes_needed(self, tokens: int) -> int:
        """Bytes the step allocates past the forward's start, with ``tokens`` real tokens in the forward."""
        pending_gradients = sum(size for param, size in self.gradient_bytes if param.grad is None)
        return tokens * self.activation_bytes_per_token + self.gathered_bytes + pending_gradients


def layers_skipping_recompute(bound: RecomputeSkipBound, tokens: int) -> list[GradientCheckpointingLayer]:
    """COLLECTIVE across the world on a multi-rank run: the checkpointed text decoder layers a training forward of
    ``tokens`` tokens runs uncheckpointed, all of them or none. Every rank takes the world's answer, as a rank replaying
    a layer its peers do not would issue a tensor-parallel or FSDP collective they never join."""
    checkpointed = [layer for layer in bound.layers if layer.gradient_checkpointing]
    reading = usable_device_bytes(bound.device) if checkpointed else None
    fits = reading is not None and fits_device(bound.bytes_needed(tokens), *reading)
    if is_multi_rank_run():
        fits = bool(rank_min([int(fits)])[0])
    return checkpointed if fits else []
