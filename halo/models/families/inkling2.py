# Modified by the team led by @JumbikTank for the Halo Competition.
"""Inkling 2's patched forwards, on its classes and on Inkling-2-Mini's copies of them: the router and Mini's message
gates at the run dtype, the compact relative logits ``inkling2_relative_flex`` reads, short convolutions whose taps
stop at the start of each packed document, and the block and message attention residuals as plain matmuls."""

from __future__ import annotations

import functools
import inspect
import math

import torch
import torch._dynamo
import torch.nn as nn
import torch.nn.functional as F
import transformers.models.inkling2.modeling_inkling2 as inkling2_modeling
import transformers.models.inkling2_loop.modeling_inkling2_loop as inkling2_loop_modeling

from halo.env import env_flag
from halo.hardware import device_total_bytes
from halo.models.attention.inkling2_relative_flex import INKLING2_RELATIVE_FLEX
from halo.models.gradient_checkpointing import patch_layer_forward
from halo.models.gradient_checkpointing_plan import CUDA_MEMORY
from halo.models.introspection.loops import layer_passes
from halo.models.introspection.param_roles import FP32_INTERLAYER_RESIDUAL_ATTR
from halo.models.recompute_budget import TrailingRecomputeBudget
from halo.models.segment_markers import positions_restart
from halo.models.upstream.upstream_guard import takes_legacy_cache_names, verify_upstream_parameters
from halo.runtime.ranks import get_global_world_size

# ``Inkling2TopKRouter``'s renormalization floor.
_TOPK_WEIGHT_NORM_EPS = 1e-20
# Kept for the parity tests: this module is the only one that replaces them.
UPSTREAM_GET_RELATIVE_DISTANCE = inkling2_modeling.get_relative_distance
UPSTREAM_BLOCK_ATTENTION_RESIDUAL_FORWARD = inkling2_modeling.Inkling2BlockAttentionResidual.forward
UPSTREAM_LOOP_GET_RELATIVE_DISTANCE = inkling2_loop_modeling.get_relative_distance
UPSTREAM_MESSAGE_ATTENTION_RESIDUAL_FORWARD = inkling2_loop_modeling.Inkling2LoopMessageAttentionResidual.forward

# Set on the forward's ``position_ids``: per kernel size, the convolution taps that cross a document start, and
# whether a row restarts.
_CROSSING_TAPS_ATTR = "_inkling2_crossing_taps"
_RESTARTS_ATTR = "_inkling2_restarts"

# Decoder layer calls on these devices run compiled (``compiled_forward``); tests widen it to the CPU.
COMPILED_LAYER_DEVICES = ("cuda",)
COMPILED_LAYERS_ENV = "HALO_INKLING2_COMPILED_LAYERS"
COMPILE_BACKEND = "inductor"
# Graphs one decoder layer class's forward compiles: its layers' variants, in both grad modes.
_RECOMPILE_LIMIT = 64
_compiled_forwards: dict = {}
RECOMPUTE_BUDGET_ENV = "HALO_INKLING2_RECOMPUTE_BUDGET"
# Where the recompute budget runs, and its memory readings; tests swap in their own.
RECOMPUTE_BUDGET_DEVICES = ("cuda",)
RECOMPUTE_MEMORY = CUDA_MEMORY
_RECOMPUTE_BUDGET_ATTR = "_halo_recompute_budget"


def _router_forward(self, hidden_states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The upstream router matmuls fp32 hidden states against a weight transformers pins to fp32; the toolkit trains
    that weight at the run dtype (FSDP2 takes one dtype per shard group), so it is upcast at use."""
    flat = hidden_states.float().reshape(-1, self.hidden_dim)
    logits = F.linear(flat, self.weight.float())
    scores = self.score_fn(logits)
    indices = torch.topk(scores + self.e_score_correction_bias, self.top_k, dim=-1, sorted=False).indices
    weights = scores.gather(1, indices)
    weights = weights / (weights.sum(dim=-1, keepdim=True) + _TOPK_WEIGHT_NORM_EPS)
    return logits, weights * self.routed_scaling_factor, indices


def _block_attention_residual_forward(self, block_states, partial_block_states):
    """Each position's queries attend over its block states, as two matmuls and a softmax over the blocks. Under SDPA the
    memory-efficient kernel's backward holds a gradient tile of a whole query block per position, three times this peak
    at Inkling-2-Small's width; upstream's attention interface runs the eager attention for this family, the same two
    matmuls."""
    stacked_states = torch.cat([block_states, partial_block_states.unsqueeze(-2)], dim=-2).float()
    stacked_states = self.norm(stacked_states)
    queries = self.query.float().view(-1, stacked_states.shape[-1])
    return _attend_over_blocks(stacked_states, queries).unbind(-2)


def _attend_over_blocks(stacked_states: torch.Tensor, queries: torch.Tensor) -> torch.Tensor:
    """``[..., blocks, hidden]`` normalized states read by ``[queries, hidden]``: ``[..., queries, hidden]``, softmax
    over the blocks. Compiled, both products are reductions Inductor fuses with the norm, where a matmul over a few
    blocks and queries runs as a memory-bound gemv and a batched matmul per call."""
    scale = stacked_states.shape[-1] ** -0.5
    if torch.compiler.is_compiling():
        weights = ((stacked_states.unsqueeze(-2) * queries).sum(-1) * scale).softmax(dim=-2)
        return (weights.unsqueeze(-1) * stacked_states.unsqueeze(-2)).sum(-3)
    # [..., blocks, queries], normalized over the blocks
    weights = (stacked_states @ queries.T * scale).softmax(dim=-2)
    return weights.transpose(-1, -2) @ stacked_states


def _gate_projection(linear: nn.Module, inputs: torch.Tensor) -> torch.Tensor:
    """``linear`` through its own call, which FSDP2's unshard hooks and a PEFT adapter wrap, on input at its weight's
    dtype: fp32 where the run keeps the pin (fp32 masters), the run dtype where it casts it, which upstream's fp32
    input would not meet."""
    return linear(inputs.to(linear.weight.dtype)).float()


def _message_gate_forward(self, hidden_states: torch.Tensor, message: torch.Tensor) -> torch.Tensor:
    """Inkling-2-Mini's ``(1 - forget) * hidden + gain * message``. Upstream runs the two gate projections on fp32
    inputs against the weights it pins to fp32, which the run dtype casts."""
    hidden_states, message = hidden_states.float(), message.float()
    gate_hidden_states = torch.cat([self.norm(hidden_states), self.norm(message)], dim=-1)
    gate_hidden_states = self.down_proj(gate_hidden_states.to(self.down_proj.weight.dtype)).float()
    forget_gate = torch.tanh(_gate_projection(self.forget_gate_proj, gate_hidden_states))
    message_gate = torch.tanh(_gate_projection(self.message_gate_proj, gate_hidden_states))
    return (1 - forget_gate) * hidden_states + message_gate * message


def _message_attention_residual_forward(self, block_states, partial_block_states, loop_layer_idx):
    """Inkling-2-Mini's messages: a looped layer's four queries (query, key, value, MLP) attend over the previous
    pass's block states, as :func:`_block_attention_residual_forward`. Upstream hands them to the attention interface,
    which under ``inkling2_relative_flex`` would run the toolkit kernel on a call that has no heads. The model's loop
    calls it outside the decoder layers, so it runs compiled on its own where they do."""
    read = compiled_forward(_message_read) if runs_compiled(block_states) else _message_read
    return read(self, block_states, partial_block_states, loop_layer_idx)


def _message_read(self, block_states, partial_block_states, loop_layer_idx):
    stacked_states = torch.cat([block_states, partial_block_states.unsqueeze(-2)], dim=-2).float()
    # [..., blocks, hidden] read by the layer's four queries -> [..., 4, hidden]
    return _attend_over_blocks(self.norm(stacked_states), self.query[loop_layer_idx].float())


def _relative_distance_forward(upstream):
    """Without a cache, every layer's distance is ``arange(q)[:, None] - arange(q)[None, :]``, which the model builds
    as two dense int64 ``[q_len, q_len]`` matrices held through the decoder loop (16 GiB at 32,768 tokens) while
    ``inkling2_relative_flex`` reads only their shape. Here it is a zero-stride view of that shape, and the eager bias
    rebuilds the values for its own layer."""

    @functools.wraps(upstream)
    def get_relative_distance(inputs_embeds, cache, is_sliding):
        if cache is not None:
            return upstream(inputs_embeds, cache, is_sliding)
        q_len = inputs_embeds.shape[1]
        return torch.zeros((), dtype=torch.long, device=inputs_embeds.device).expand(q_len, q_len)

    return get_relative_distance


def _relative_position_bias_forward(upstream):
    """Under ``inkling2_relative_flex``, the ``[batch, heads, q_len, rel_extent]`` logits in place of the dense
    ``[batch, heads, q_len, kv_len]`` bias the eager path adds."""

    def forward(self, hidden_states, relative_distance, position_ids):
        # A KV-cache decode step has fewer queries than keys and runs the eager attention.
        q_len, kv_len = relative_distance.shape[-2:]
        if not getattr(self, "emits_compact_logits", False) or q_len != kv_len:
            if relative_distance.stride() == (0, 0):  # get_relative_distance's stand-in for an uncached forward
                positions = torch.arange(q_len, device=relative_distance.device)
                relative_distance = positions[:, None] - positions[None, :]
            return upstream(self, hidden_states, relative_distance, position_ids)
        relative_states = self.linear(hidden_states).view(*hidden_states.shape[:-1], self.num_heads, -1)
        relative_states = self.norm(relative_states, position_ids)
        # relative_states: [batch, q_len, num_heads, d_rel] -> [batch, num_heads, q_len, rel_extent]
        return (relative_states @ self.proj).transpose(1, 2)

    return forward


def _decoder_layer_forward(upstream):
    """Sets what the layer's patched modules read for this call: whether the relative logits stay compact, and on each
    short convolution the ``position_ids`` of a full-sequence forward (None under a KV cache) with the taps that cross
    a document start. Set per layer call, so a gradient-checkpoint recompute, which calls the layer again, sets it too,
    as does each pass of a looped layer. A full-sequence call on CUDA runs the class's own forward compiled
    (:func:`compiled_forward`): transformers' wrappers around it (the checkpointing one, inner here, and the cache
    keyword rename this forward takes itself) are shared by every layer class and would put all of them in one
    compile cache, keyed on the layer's checkpointing flag."""
    layer_forward = inspect.unwrap(upstream)

    @takes_legacy_cache_names
    @functools.wraps(upstream)
    def forward(self, *args, **kwargs):
        attention = self.self_attn
        attention.relative_position_bias.emits_compact_logits = (
            attention.config._attn_implementation == INKLING2_RELATIVE_FLEX
        )
        uncached = kwargs.get("cache") is None
        positions = kwargs.get("position_ids") if uncached else None
        hidden_states = args[0] if args else kwargs["hidden_states"]
        convolutions = (
            attention.k_proj.sconv,
            attention.v_proj.sconv,
            self.post_attention_convolution,
            self.post_mlp_convolution,
        )
        for convolution in convolutions:
            convolution.document_positions = positions
            # Eager: the taps are a host-side read of position_ids, which a compiled layer cannot trace.
            convolution.document_taps = _layer_crossing_taps(convolution, hidden_states)
        try:
            if uncached and runs_compiled(hidden_states):
                return compiled_forward(layer_forward)(self, *args, **kwargs)
            return upstream(self, *args, **kwargs)
        finally:
            for convolution in convolutions:
                convolution.document_positions = None
                convolution.document_taps = ()

    return forward


def runs_compiled(tensor: torch.Tensor) -> bool:
    """Whether a full-sequence call on ``tensor`` runs compiled (:func:`compiled_forward`): on CUDA, unless
    ``HALO_INKLING2_COMPILED_LAYERS=0``."""
    return tensor.device.type in COMPILED_LAYER_DEVICES and env_flag(COMPILED_LAYERS_ENV, default=True)


def compiled_forward(forward):
    """``forward`` (a decoder layer class's, or the expert activation's) under ``torch.compile``, built once per
    function. Every module of the class shares its graphs, the parameters passed as inputs; a graph is specialized on
    what differs between layers (a block boundary, a first pass without messages, grad mode) and each block count
    after the first runs one dynamic graph. Inside a layer the attention kernel and the routed experts run eager
    between the graphs (:func:`~halo.models.attention.inkling2_relative_flex.register_inkling2_relative_flex`,
    ``EPInkling2MoELayer.forward``)."""
    compiled = _compiled_forwards.get(forward)
    if compiled is None:
        # Inductor times a reduction's candidate configs on its first call and keeps the fastest, so each cold compile
        # can sum in another order; its deterministic mode picks the config by heuristic, for this compile alone.
        options = {"deterministic": True} if COMPILE_BACKEND == "inductor" else None
        # A layer's index, read only to pick its cache layer, would otherwise specialize one graph per layer; every
        # variant above is one cache entry of the forward, past the default limit (8), which would run the rest eager.
        compiled = torch._dynamo.config.patch(allow_unspec_int_on_nn_module=True, recompile_limit=_RECOMPILE_LIMIT)(
            torch.compile(forward, backend=COMPILE_BACKEND, options=options)
        )
        _compiled_forwards[forward] = compiled
    return compiled


def _causal_conv1d(context: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None) -> torch.Tensor:
    """``causal_conv1d_fn`` over ``[batch, channels, seq]`` as shifted products, summed in its tap order, which a
    compiled graph fuses with the convolution's residual instead of calling the extension."""
    kernel_size, seq_len = weight.shape[-1], context.shape[-1]
    out = None
    for tap in range(kernel_size):
        lag = kernel_size - 1 - tap
        term = weight[:, tap, None] * F.pad(context, (lag, 0))[..., :seq_len]
        out = term if out is None else out + term
    return out if bias is None else out + bias[:, None]


def crossing_taps(position_ids: torch.Tensor, kernel_size: int) -> tuple[tuple[int, torch.Tensor], ...]:
    """Per lag, the tokens of a one-row ``position_ids`` whose tap at that lag reaches into the previous document:
    ``position < lag <= token index``. Empty on a row holding one document."""
    cache = getattr(position_ids, _CROSSING_TAPS_ATTR, None)
    if cache is None:
        cache = {}
        setattr(position_ids, _CROSSING_TAPS_ATTR, cache)
    if kernel_size not in cache:
        positions = position_ids[0]
        index = torch.arange(positions.shape[0], device=positions.device)
        taps = []
        for lag in range(1, kernel_size):
            tokens = torch.nonzero((positions < lag) & (index >= lag)).squeeze(-1)
            if tokens.numel():
                taps.append((lag, tokens))
        cache[kernel_size] = tuple(taps)
    return cache[kernel_size]


def _has_restart(position_ids: torch.Tensor) -> bool:
    restarts = getattr(position_ids, _RESTARTS_ATTR, None)
    if restarts is None:
        restarts = positions_restart(position_ids)
        setattr(position_ids, _RESTARTS_ATTR, restarts)
    return restarts


def _layer_crossing_taps(convolution, hidden_states: torch.Tensor) -> tuple[tuple[int, torch.Tensor], ...]:
    positions = getattr(convolution, "document_positions", None)
    if positions is None or positions.dim() != 2:
        return ()
    if positions.shape[0] != 1:
        if _has_restart(positions):
            raise ValueError(
                f"position_ids of shape {tuple(positions.shape)} restart inside a row: the short convolutions stop "
                "their taps at document starts on one [1, N] row only; packed documents run as one [1, N] row."
            )
        return ()
    taps = crossing_taps(positions, convolution.conv_kernel_size)
    if taps and hidden_states.shape[0] != 1:
        raise ValueError(
            f"A batch of {hidden_states.shape[0]} rows shares one position_ids row that restarts; packed documents "
            "run as one [1, N] row."
        )
    return taps


def _short_convolution_forward(upstream):
    """On a packed row, the upstream convolution less the taps that reach into the previous document; a row holding
    one document runs the upstream forward."""

    @takes_legacy_cache_names
    def forward(self, hidden_states, dynamic_input=None, cache=None, conv_mask=None, cache_offset=0, **kwargs):
        taps = () if cache is not None else getattr(self, "document_taps", ())
        traced = cache is None and kwargs.get("seq_idx") is None and torch.compiler.is_compiling()
        if not taps and not traced:
            return upstream(
                self,
                hidden_states,
                dynamic_input,
                cache=cache,
                conv_mask=conv_mask,
                cache_offset=cache_offset,
                **kwargs,
            )
        input_dtype = hidden_states.dtype
        residual = hidden_states.float()
        context = inkling2_modeling.apply_mask_to_padding_states(residual, conv_mask).transpose(1, 2)
        weight = self.conv1d.weight.squeeze(1)
        conv = _causal_conv1d if traced else inkling2_modeling.causal_conv1d_fn
        out = conv(context, weight, self.conv1d.bias)
        # Output t sums weight[:, K - 1 - lag] * x[t - lag]; remove the terms whose source token is another document's.
        for lag, tokens in taps:
            leaked = weight[:, self.conv_kernel_size - 1 - lag, None] * context[0][:, tokens - lag]
            out = out.index_add(-1, tokens, -leaked.to(out.dtype).unsqueeze(0))
        out = (out.transpose(1, 2) + residual) / math.sqrt(self.conv_kernel_size + 1)
        return out.to(input_dtype)

    return forward


def _dynamic_short_convolution_forward(upstream):
    """On a packed row, the upstream convolution with each tap's weight zeroed where it reaches into the previous
    document; a row holding one document runs the upstream forward."""

    @takes_legacy_cache_names
    def forward(self, hidden_states, dynamic_input, cache=None, conv_mask=None, cache_offset=0, **kwargs):
        taps = () if cache is not None else getattr(self, "document_taps", ())
        if not taps:
            return upstream(
                self,
                hidden_states,
                dynamic_input,
                cache=cache,
                conv_mask=conv_mask,
                cache_offset=cache_offset,
                **kwargs,
            )
        kernel_size = self.conv_kernel_size
        input_dtype = hidden_states.dtype
        batch_size, seq_len, hidden_size = hidden_states.shape
        dynamic_weights = self.weight_proj(dynamic_input).float()
        dynamic_weights = dynamic_weights.view(batch_size, seq_len, self.num_heads, 1, kernel_size)
        weights = self.static_weight.float().T.view(self.num_heads, -1, kernel_size) + dynamic_weights
        # The tap at lag l reads the token l back, which is in this token's document only while l <= its position.
        positions = self.document_positions[0]
        reach = positions[:, None] >= torch.arange(kernel_size, device=positions.device)
        weights = weights * reach[None, :, None, None, :]

        residual = hidden_states.float()
        context = inkling2_modeling.apply_mask_to_padding_states(residual, conv_mask).transpose(1, 2)
        context = F.pad(context, (kernel_size - 1, 0))
        windows = context.unfold(-1, kernel_size, 1).flip(-1).transpose(1, 2)
        windows = windows.reshape(batch_size, seq_len, self.num_heads, -1, kernel_size)
        out = (windows * weights).sum(-1).reshape(batch_size, seq_len, hidden_size)
        return ((out + residual) / math.sqrt(2 * kernel_size + 1)).to(input_dtype)

    return forward


_CONVOLUTION_PARAMETERS = ("self", "hidden_states", "dynamic_input", "cache", "conv_mask", "cache_offset", "kwargs")


def _patch_module(modeling, prefix: str, decoder_layers: tuple[str, ...]) -> None:
    """One modeling module's copies of the Inkling 2 classes, ``prefix`` naming them (``Inkling2``, ``Inkling2Loop``)."""

    def cls(name: str):
        return getattr(modeling, f"{prefix}{name}")

    router = cls("TopKRouter")
    if router.forward is _router_forward:
        return
    upstream = {
        "relative_distance": modeling.get_relative_distance,
        "relative_position_bias": cls("RelativePositionBias").forward,
        "short_convolution": cls("ShortConvolution").forward,
        "dynamic_short_convolution": cls("DynamicShortConvolution").forward,
    }
    verify_upstream_parameters(router.forward, ("self", "hidden_states"), "_router_forward")
    verify_upstream_parameters(
        upstream["relative_distance"], ("inputs_embeds", "cache", "is_sliding"), "_relative_distance_forward"
    )
    verify_upstream_parameters(
        upstream["relative_position_bias"],
        ("self", "hidden_states", "relative_distance", "position_ids"),
        "_relative_position_bias_forward",
    )
    verify_upstream_parameters(upstream["short_convolution"], _CONVOLUTION_PARAMETERS, "_short_convolution_forward")
    verify_upstream_parameters(
        upstream["dynamic_short_convolution"], _CONVOLUTION_PARAMETERS, "_dynamic_short_convolution_forward"
    )
    verify_upstream_parameters(
        cls("BlockAttentionResidual").forward,
        ("self", "block_states", "partial_block_states"),
        "_block_attention_residual_forward",
    )
    patch_layer_forward(router, _router_forward)
    modeling.get_relative_distance = _relative_distance_forward(upstream["relative_distance"])
    patch_layer_forward(cls("BlockAttentionResidual"), _block_attention_residual_forward)
    patch_layer_forward(
        cls("RelativePositionBias"), _relative_position_bias_forward(upstream["relative_position_bias"])
    )
    patch_layer_forward(cls("ShortConvolution"), _short_convolution_forward(upstream["short_convolution"]))
    patch_layer_forward(
        cls("DynamicShortConvolution"), _dynamic_short_convolution_forward(upstream["dynamic_short_convolution"])
    )
    for name in decoder_layers:
        layer = cls(name)
        patch_layer_forward(layer, _decoder_layer_forward(layer.forward))
    text_model = cls("TextModel")
    text_model.forward = _text_model_forward(text_model.forward)


def _text_model_forward(upstream):
    """A training forward on CUDA under gradient checkpointing runs its trailing layers unchecked while their
    activations fit (:class:`~halo.models.recompute_budget.TrailingRecomputeBudget`, one per model), unless
    ``HALO_INKLING2_RECOMPUTE_BUDGET=0``. The embedding runs here, as upstream would, so its output's gradient, the
    backward's last, reads the step's peak."""

    @functools.wraps(upstream)
    def forward(self, input_ids=None, *args, inputs_embeds=None, **kwargs):
        budget = _recompute_budget(self)
        if budget is None:
            return upstream(self, input_ids, *args, inputs_embeds=inputs_embeds, **kwargs)
        if inputs_embeds is None:
            inputs_embeds, input_ids = self.embed_tokens(input_ids), None
        with budget.forward(inputs_embeds.shape[:-1].numel(), inputs_embeds):
            return upstream(self, input_ids, *args, inputs_embeds=inputs_embeds, **kwargs)

    return forward


def _recompute_budget(model) -> TrailingRecomputeBudget | None:
    """The model's budget on a single-process training forward; ranks of a wider world could each settle on a tail of
    their own, and an EP rank's peak moves with its routing between steps."""
    if not (model.training and torch.is_grad_enabled() and env_flag(RECOMPUTE_BUDGET_ENV, default=True)):
        return None
    device = model.embed_tokens.weight.device
    if device.type not in RECOMPUTE_BUDGET_DEVICES or get_global_world_size() > 1:
        return None
    layers = list(model.layers)
    if not any(layer.gradient_checkpointing for layer in layers):
        return None
    budget = model.__dict__.get(_RECOMPUTE_BUDGET_ATTR)
    if budget is None:
        budget = TrailingRecomputeBudget(
            layers, list(layer_passes(model.config)), device_total_bytes(str(device)), RECOMPUTE_MEMORY
        )
        model.__dict__[_RECOMPUTE_BUDGET_ATTR] = budget
    return budget


def apply_inkling2_patches() -> None:
    """Inkling 2's and Inkling-2-Mini's modules, each patched once."""
    _patch_module(inkling2_modeling, "Inkling2", ("SlidingDecoderLayer", "FullDecoderLayer"))
    message_residual = inkling2_loop_modeling.Inkling2LoopMessageAttentionResidual
    message_gate = inkling2_loop_modeling.Inkling2LoopMessageGate
    if message_residual.forward is not _message_attention_residual_forward:
        verify_upstream_parameters(
            message_residual.forward,
            ("self", "block_states", "partial_block_states", "loop_layer_idx"),
            "_message_attention_residual_forward",
        )
        verify_upstream_parameters(message_gate.forward, ("self", "hidden_states", "message"), "_message_gate_forward")
    _patch_module(
        inkling2_loop_modeling,
        "Inkling2Loop",
        ("SlidingDecoderLayer", "FullDecoderLayer", "SlidingLoopDecoderLayer", "FullLoopDecoderLayer"),
    )
    if message_residual.forward is not _message_attention_residual_forward:
        patch_layer_forward(message_residual, _message_attention_residual_forward)
        patch_layer_forward(message_gate, _message_gate_forward)
    # A later pass hands each looped layer its messages as an fp32 positional input, which one process keeps fp32. The
    # FSDP2 wrap's forward-input cast would round them to the run dtype at every looped layer, so it is left off.
    for name in ("SlidingLoopDecoderLayer", "FullLoopDecoderLayer"):
        setattr(getattr(inkling2_loop_modeling, f"Inkling2Loop{name}"), FP32_INTERLAYER_RESIDUAL_ATTR, True)
