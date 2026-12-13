# Modified by the team led by @JumbikTank for the Halo Competition.
# Adapted from https://github.com/Droptops/halo/tree/fa9ef5eac90c31c2d958f076e59c2692f5b24df2
# The statement below assumes unchanged kernels. Choosing the compiled decoder can change rounding.
"""``HALO_OFFLINE_GRPO_SKIP_RECOMPUTE``: which checkpointed decoder layers an offline GRPO training forward runs
uncheckpointed, because its activations fit the device. The same kernels see the same values, so the loss and every
gradient match the checkpointed step's bitwise on deterministic kernels. Adapted from the scoped uncheckpointing in the
Qwen3 family module of Droptops' Halo fork (github.com/Droptops/halo at fa9ef5ea)."""

from __future__ import annotations

import torch
from transformers.modeling_layers import GradientCheckpointingLayer

from halo.models.gradient_checkpointing_plan import DENSE_BUDGET_FRACTION, plan_layers
from halo.models.introspection.config_access import text_config
from halo.models.introspection.unwrapping import base_transformers_model
from halo.runtime.consensus import rank_min
from halo.runtime.ranks import is_multi_rank_run

# Hidden states' worth of memory a dense decoder layer keeps per token for its backward. Qwen3-4B keeps 33 in the
# decoder and about 38 with the loss (agent-docs/reference/gpu-training-theory.md, "Activations").
HIDDEN_STATES_PER_LAYER = 48


def usable_device_bytes(device: torch.device) -> tuple[int, int] | None:
    """``(usable, total)``: the driver's free bytes plus what the caching allocator holds unused. None off CUDA."""
    if device.type != "cuda":
        return None
    free, total = torch.cuda.mem_get_info(device)
    return free + torch.cuda.memory_reserved(device) - torch.cuda.memory_allocated(device), total


def _fits(model: torch.nn.Module, layers: list[GradientCheckpointingLayer], tokens: int) -> bool:
    """Every layer's saved activations at ``tokens`` and the gradients the backward has yet to allocate fit the
    usable bytes, net of the share of the device the checkpointing plan leaves free."""
    weight = next(layers[0].parameters())
    reading = usable_device_bytes(weight.device)
    if reading is None:
        return False
    usable, total = reading
    hidden_size = text_config(base_transformers_model(model).config).hidden_size
    activations = tokens * len(layers) * HIDDEN_STATES_PER_LAYER * hidden_size * weight.element_size()
    gradients = sum(p.numel() * p.element_size() for p in model.parameters() if p.requires_grad and p.grad is None)
    return activations + gradients <= usable - int(total * (1 - DENSE_BUDGET_FRACTION))


def layers_skipping_recompute(model: torch.nn.Module, tokens: int) -> list[GradientCheckpointingLayer]:
    """COLLECTIVE across the world on a multi-rank run: the checkpointed text decoder layers a training forward of
    ``tokens`` tokens (an upper bound) runs uncheckpointed, all of them or none. Every rank takes the world's answer,
    as a rank replaying a layer its peers do not would issue a tensor-parallel or FSDP collective they never join."""
    layers = plan_layers(model)
    fits = any(layer.gradient_checkpointing for layer in layers) and _fits(model, layers, tokens)
    if is_multi_rank_run():
        fits = bool(rank_min([int(fits)])[0])
    return [layer for layer in layers if layer.gradient_checkpointing] if fits else []
