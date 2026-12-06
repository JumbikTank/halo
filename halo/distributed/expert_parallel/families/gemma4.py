"""EP layer for Gemma-4 routed experts (the router is in the parent decoder layer)."""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar

import torch
import torch.nn as nn

from halo.distributed.expert_parallel.moe_layer.layer import EPMoELayerBase
from halo.models.moe.family_specs import GEMMA4

_REWARD_ATTENDED: ContextVar[torch.Tensor | None] = ContextVar("gemma4_reward_attended", default=None)


@contextmanager
def gemma4_reward_attention(attention_mask: torch.Tensor):
    """Scope the right-padded, row-major BT batch to its synchronous Gemma forward."""
    attended = attention_mask.bool()
    # The score head can pool column zero of a completely masked row; leave such rows untouched.
    token = _REWARD_ATTENDED.set((attended | ~attended[:, :1]).reshape(-1))
    try:
        yield
    finally:
        _REWARD_ATTENDED.reset(token)


def _reward_route_keep(indices: torch.Tensor, attended: torch.Tensor, experts_per_rank: int, ranks: int) -> torch.Tensor:
    routes = indices.flatten()
    positions = torch.arange(routes.numel(), device=routes.device)
    valid = attended[:, None].expand_as(indices).flatten()
    owners = routes // experts_per_rank
    # If this sender reaches a bank only through padding, keep one original route.
    # A rank receiving nothing skips the entire bank's AdamW step instead of applying its zero gradient.
    first = positions.new_full((ranks,), routes.numel())
    first.scatter_reduce_(0, owners, positions.masked_fill(valid, -1), reduce="amin")
    return (valid | (positions == first[owners])).view_as(indices)


class EPGemma4MoELayer(EPMoELayerBase):
    """EP layer for ``Gemma4TextExperts``. Gemma4 inlines MoE compute in its decoder layer, so only the experts are
    replaced; the sibling router stays FSDP-managed and bf16 (fp32 would reach DeepEP's bf16-only combine)."""

    HF_MODULE_NAMES = ("Gemma4TextExperts",)
    FAMILY = GEMMA4

    # The router is a sibling module in the decoder layer, so only expert grad-sync hooks register.
    _ROUTER_ATTR = None

    @classmethod
    def _find_experts_container(cls, layer: nn.Module) -> nn.Module:
        """The wrapped module is itself the expert container."""
        return layer

    def _adopt_routing(self, original_layer: nn.Module) -> None:
        """No-op: the sibling ``Gemma4TextRouter`` passes the routing decision in already made."""

    def forward(  # type: ignore[override]
        self,
        hidden_states: torch.Tensor,
        top_k_index: torch.Tensor,
        top_k_weights: torch.Tensor,
    ) -> torch.Tensor:
        """Match ``Gemma4TextExperts.forward``: tokens are already flat ``[B*S, H]``."""
        indices, weights = top_k_index.long(), top_k_weights.float()
        attended = _REWARD_ATTENDED.get()
        if attended is not None and self.ep_size > 1 and self._use_grouped_mm and hidden_states.dtype == torch.bfloat16:
            if attended.numel() != hidden_states.size(0):
                raise ValueError("Gemma reward attention mask does not match the flattened expert input")
            keep = _reward_route_keep(indices, attended, self.experts_per_rank, self.ep_size)
            indices = indices.masked_fill(~keep, -1)
            weights = weights.masked_fill(~keep, 0)
        return self._dispatch_compute_combine(hidden_states, indices, weights, hidden_states.dtype)
