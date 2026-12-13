"""Mistral 4's decoder layer under the terminal-projection skips of a reentrant checkpoint's recompute
(:mod:`~halo.models.recompute_terminal`)."""

import torch.nn as nn
import transformers.models.mistral4.modeling_mistral4 as mistral4_modeling

from halo.models.recompute_terminal import patch_terminal_skips


def _layer_terminals(layer: nn.Module) -> tuple[nn.Module, ...]:
    """A layer returns its residual plus its MLP's output: a dense layer's MLP ends in ``down_proj``, and a MoE
    (upstream's or the EP layer that adopted its modules) adds its shared expert, ending in ``down_proj``, to the
    routed output."""
    mlp = layer.mlp
    if isinstance(mlp, mistral4_modeling.Mistral4MLP):
        return mlp, mlp.down_proj
    shared = mlp.shared_experts
    return mlp, shared, shared.down_proj


def apply_mistral4_patches() -> None:
    """Idempotent."""
    patch_terminal_skips(mistral4_modeling.Mistral4DecoderLayer, _layer_terminals)
