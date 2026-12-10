"""Qwen3's dense decoder layer as one ``torch.compile``d function over a packed varlen row, for a training forward
bound by kernel launches rather than GPU work. The eager layer launches each norm, rotary, activation and residual add
as its own kernel through Python wrappers (Liger's among them) and dispatches every op through autograd; compiled with
the token dimension symbolic, its norms, rotary and residuals fuse into a few Triton kernels, its matmuls stay cuBLAS
calls, FA3 is called through :mod:`halo.models.attention.fa3_varlen`, and the backward is one compiled graph. The math
is transformers' own Qwen3 layer (fp32 norm statistics, the activation dtype elsewhere); only the rounding of the fused
kernels differs from the eager kernels'."""

from __future__ import annotations

import functools
from collections.abc import Callable, Iterator
from contextlib import contextmanager

import torch
import torch.nn.functional as F
from torch import nn
from torch.distributed.tensor import DTensor

from halo.models.attention.fa3_varlen import fa3_causal_varlen
from halo.models.attention.selection import effective_attn_implementation
from halo.models.introspection.config_access import text_config
from halo.models.introspection.module_tree import backbone_with_layers, decoder_layers
from halo.models.introspection.unwrapping import base_transformers_model

PACKED_LAYER_MODEL_TYPES = ("qwen3",)
_PROJECTIONS = (
    "self_attn.q_proj",
    "self_attn.k_proj",
    "self_attn.v_proj",
    "self_attn.o_proj",
    "mlp.gate_proj",
    "mlp.up_proj",
    "mlp.down_proj",
)
_NORMS = ("input_layernorm", "self_attn.q_norm", "self_attn.k_norm", "post_attention_layernorm")
# The weights a layer hands the compiled function, in its argument order.
_WEIGHTS = (
    "input_layernorm",
    "self_attn.q_proj",
    "self_attn.k_proj",
    "self_attn.v_proj",
    "self_attn.q_norm",
    "self_attn.k_norm",
    "self_attn.o_proj",
    "post_attention_layernorm",
    "mlp.gate_proj",
    "mlp.up_proj",
    "mlp.down_proj",
)
# liger-kernel 0.8.4 runs a grad-carrying rotary of at least this many q head-rows (tokens x heads) through its CuTe DSL
# kernel instead of the Triton one whose math this layer fuses (``_ROPE_AUTO_MIN_Q_ROWS``).
LIGER_CUTE_ROPE_MIN_Q_ROWS = 131072
# The warm-up's rows, by token count, then the longest row :meth:`PackedLayers.serves` admits: inductor's fusion
# decisions bound each graph's token count to a range around the count it compiled at (on Qwen3-4B, H200: 2-1,279
# and 2,048-5,119), so one row per range leaves no step to compile. Each row is two documents, the last of
# ``_WARM_LAST_DOCUMENT`` tokens, so the graphs keep the longest document and the document count symbolic too.
_WARM_ROW_TOKENS = (17, 1600)
_WARM_LAST_DOCUMENT = 9

PackedLayer = Callable[..., torch.Tensor]
Attention = Callable[[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int, float], torch.Tensor]


def packed_layers_refusal(model: nn.Module) -> str | None:
    """Why ``model``'s decoder layers cannot run as :func:`build_packed_layer`'s function, or ``None``."""
    base = base_transformers_model(model)
    config = text_config(base.config)
    if config.model_type not in PACKED_LAYER_MODEL_TYPES:
        return f"model type {config.model_type!r} has no packed layer"
    if (attention := effective_attn_implementation(config)) != "flash_attention_3":
        return f"attention is {attention!r}, not flash_attention_3"
    if config.hidden_act != "silu" or config.attention_dropout:
        return "the layer's activation is not SiLU or its attention drops out"
    if any(kind != "full_attention" for kind in getattr(config, "layer_types", None) or ()):
        return "some layers attend through a sliding window"
    for layer in decoder_layers(backbone_with_layers(base)):
        for name in _PROJECTIONS:
            projection = layer.get_submodule(name)
            if type(projection) is not nn.Linear or projection.bias is not None:
                return f"{name} is a {type(projection).__name__} with a bias or adapter, not a plain bias-free Linear"
        for name in _NORMS:
            norm = layer.get_submodule(name)
            if getattr(norm, "offset", 0.0) or getattr(norm, "casting_mode", "llama") != "llama":
                return f"{name} scales by an offset weight or casts as {norm.casting_mode!r}"
    if any(isinstance(parameter, DTensor) for parameter in base.parameters()):
        return "the parameters are sharded (TP or FSDP)"
    return None


def _rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """Qwen3RMSNorm (and Liger's llama casting mode): statistics in fp32, the scale in the activation dtype."""
    normed = x.float()
    normed = normed * torch.rsqrt(normed.pow(2).mean(-1, keepdim=True) + eps)
    return weight * normed.to(x.dtype)


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def build_packed_layer(config, scaling: float, attention: Attention = fa3_causal_varlen) -> PackedLayer:
    """The uncompiled layer: ``(hidden [1, N, H], cos, sin [1, N, head_dim], cu_seq_lens, max_length, *weights)`` to
    the next ``[1, N, H]``, each document of ``cu_seq_lens`` attending causally to itself only."""
    eps, head_dim = (
        config.rms_norm_eps,
        getattr(config, "head_dim", None) or config.hidden_size // config.num_attention_heads,
    )

    def layer(
        hidden, cos, sin, cu_seq_lens, max_length, ln_1, w_q, w_k, w_v, q_norm, k_norm, w_o, ln_2, w_g, w_u, w_d
    ):
        hidden = hidden[0]
        tokens = hidden.shape[0]
        x = _rms_norm(hidden, ln_1, eps)
        q = _rms_norm(F.linear(x, w_q).view(tokens, -1, head_dim), q_norm, eps)
        k = _rms_norm(F.linear(x, w_k).view(tokens, -1, head_dim), k_norm, eps)
        v = F.linear(x, w_v).view(tokens, -1, head_dim)
        cos, sin = cos[0].unsqueeze(1), sin[0].unsqueeze(1)
        q = q * cos + _rotate_half(q) * sin
        k = k * cos + _rotate_half(k) * sin
        attended = attention(q, k, v, cu_seq_lens, max_length, scaling)
        hidden = hidden + F.linear(attended.reshape(tokens, -1), w_o)
        x = _rms_norm(hidden, ln_2, eps)
        hidden = hidden + F.linear(F.silu(F.linear(x, w_g)) * F.linear(x, w_u), w_d)
        return hidden.unsqueeze(0)

    return layer


def _layer_weights(layer: nn.Module) -> tuple[torch.Tensor, ...]:
    return tuple(layer.get_submodule(name).weight for name in _WEIGHTS)


def _packed_forward(
    layer: PackedLayer,
    weights: tuple[torch.Tensor, ...],
    hidden_states: torch.Tensor,
    attention_mask: torch.Tensor | None = None,
    position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
    cu_seq_lens_q: torch.Tensor | None = None,
    max_length_q: int | None = None,
    **_,
) -> torch.Tensor:
    if attention_mask is not None or cu_seq_lens_q is None:
        raise RuntimeError("A packed decoder layer runs one varlen row: cu_seq_lens_q set, no attention mask")
    cos, sin = position_embeddings
    return layer(hidden_states, cos, sin, cu_seq_lens_q, max_length_q, *weights)


class PackedLayers:
    """``model``'s packed layer compiled with every size symbolic (the weights', parameters, stay static) and warmed
    forward and backward on rows spanning every length it serves at construction, so no training step compiles; a layer that does not
    compile raises there. :meth:`scope` runs every decoder layer through it."""

    def __init__(self, model: nn.Module):
        backbone = backbone_with_layers(base_transformers_model(model))
        self._layers = list(decoder_layers(backbone))
        # The longest row whose rotary Liger runs through Triton.
        self._max_tokens = (LIGER_CUTE_ROPE_MIN_Q_ROWS - 1) // text_config(backbone.config).num_attention_heads
        layer = torch.compile(
            build_packed_layer(text_config(backbone.config), self._layers[0].self_attn.scaling), dynamic=True
        )
        # Parameters are updated in place, so each layer's weights are read once.
        self._forwards = [functools.partial(_packed_forward, layer, _layer_weights(module)) for module in self._layers]
        for tokens in (*_WARM_ROW_TOKENS, self._max_tokens):
            documents = (tokens - _WARM_LAST_DOCUMENT, _WARM_LAST_DOCUMENT)
            self._warm(layer, backbone.rotary_emb, _layer_weights(self._layers[0]), documents)

    @staticmethod
    def _warm(
        layer: PackedLayer, rotary_emb: nn.Module, weights: tuple[torch.Tensor, ...], documents: tuple[int, ...]
    ) -> None:
        device, dtype = weights[0].device, weights[0].dtype
        lengths = torch.tensor(documents)
        cu_seq_lens = torch.cat([lengths.new_zeros(1), lengths.cumsum(0)]).to(device, torch.int32)
        hidden = torch.randn(1, int(lengths.sum()), weights[0].numel(), device=device, dtype=dtype, requires_grad=True)
        positions = torch.cat([torch.arange(int(length)) for length in lengths]).unsqueeze(0).to(device)
        with torch.inference_mode(False), torch.enable_grad():
            cos, sin = rotary_emb(hidden, positions)
            out = layer(hidden, cos, sin, cu_seq_lens, max(documents), *weights)
            torch.autograd.grad(out.sum(), hidden)

    def serves(self, tokens: int, documents: int) -> bool:
        """A training forward of one document under Liger's CuTe DSL rotary gate: the launch-bound case (batch 1).
        A micro-batch of several rows, or a longer one, keeps the eager layers and their kernels unchanged."""
        return documents == 1 and tokens <= self._max_tokens and torch.is_grad_enabled()

    @contextmanager
    def scope(self) -> Iterator[None]:
        """Each decoder layer forwards through the packed layer with its own weights for the scope; checkpointing
        still wraps it, as it wraps the layer's ``forward``."""
        rebound = [module.__dict__.get("forward") for module in self._layers]
        try:
            for module, forward in zip(self._layers, self._forwards, strict=True):
                module.forward = forward
            yield
        finally:
            for module, forward in zip(self._layers, rebound, strict=True):
                if forward is None:
                    del module.forward
                else:
                    module.forward = forward
