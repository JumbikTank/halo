"""FA3's causal self-attention over a packed varlen row as one ``torch.library`` op pair that calls
``torch.ops.flash_attn_3`` directly, opaque to a compiled region. ``flash_attn_interface.flash_attn_varlen_func`` reaches
the same kernels through an ``autograd.Function`` around its own custom op, whose per-call Python (contiguity passes, two
empty accumulator tensors) a compiled decoder layer would pay twice per layer and step: Qwen3-4B's forward and backward
over one ~600-token row took 68.7 ms through it and 50.2 ms through these ops on an H200."""

import torch

from halo.models.attention.selection import flash_attention_deterministic


def _flash_attn_3():
    import flash_attn_3._C  # noqa: F401, PLC0415 — registers torch.ops.flash_attn_3; Hopper images only

    return torch.ops.flash_attn_3


@torch.library.custom_op("halo::fa3_causal_varlen_fwd", mutates_args=(), device_types="cuda")
def fa3_causal_varlen_fwd(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, cu_seq_lens: torch.Tensor, max_length: int, scale: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """``(out, lse)`` of ``[total, heads, head_dim]`` q, k and v whose documents ``cu_seq_lens`` bounds; ``lse`` is
    ``[heads, total]`` fp32. One split, as ``flash_attn_varlen_func`` runs a training forward."""
    out, lse, *_ = _flash_attn_3().fwd(
        q,
        k,
        v,
        cu_seqlens_q=cu_seq_lens,
        cu_seqlens_k=cu_seq_lens,
        max_seqlen_q=max_length,
        max_seqlen_k=max_length,
        softmax_scale=scale,
        is_causal=True,
        num_splits=1,
    )
    return out, lse


@fa3_causal_varlen_fwd.register_fake
def _fa3_causal_varlen_fwd_fake(q, k, v, cu_seq_lens, max_length, scale):
    return q.new_empty(q.shape), q.new_empty((q.shape[1], q.shape[0]), dtype=torch.float32)


@torch.library.custom_op("halo::fa3_causal_varlen_bwd", mutates_args=(), device_types="cuda")
def fa3_causal_varlen_bwd(
    grad_out: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    out: torch.Tensor,
    lse: torch.Tensor,
    cu_seq_lens: torch.Tensor,
    max_length: int,
    scale: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """``(dq, dk, dv)``, deterministic where ``FLASH_ATTENTION_DETERMINISTIC=1`` asks transformers' flash path for it."""
    dq, dk, dv = torch.empty_like(q), torch.empty_like(k), torch.empty_like(v)
    _flash_attn_3().bwd(
        grad_out if grad_out.stride(-1) == 1 else grad_out.contiguous(),
        q,
        k,
        v,
        out,
        lse,
        dq,
        dk,
        dv,
        cu_seqlens_q=cu_seq_lens,
        cu_seqlens_k=cu_seq_lens,
        max_seqlen_q=max_length,
        max_seqlen_k=max_length,
        softmax_scale=scale,
        is_causal=True,
        deterministic=flash_attention_deterministic(),
    )
    return dq, dk, dv


@fa3_causal_varlen_bwd.register_fake
def _fa3_causal_varlen_bwd_fake(grad_out, q, k, v, out, lse, cu_seq_lens, max_length, scale):
    return torch.empty_like(q), torch.empty_like(k), torch.empty_like(v)


def _setup_context(ctx, inputs, output) -> None:
    q, k, v, cu_seq_lens, max_length, scale = inputs
    out, lse = output
    ctx.save_for_backward(q, k, v, out, lse, cu_seq_lens)
    ctx.max_length, ctx.scale = max_length, scale


def _backward(ctx, grad_out, grad_lse):
    q, k, v, out, lse, cu_seq_lens = ctx.saved_tensors
    dq, dk, dv = fa3_causal_varlen_bwd(grad_out, q, k, v, out, lse, cu_seq_lens, ctx.max_length, ctx.scale)
    return dq, dk, dv, None, None, None


fa3_causal_varlen_fwd.register_autograd(_backward, setup_context=_setup_context)


def fa3_causal_varlen(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, cu_seq_lens: torch.Tensor, max_length: int, scale: float
) -> torch.Tensor:
    """Causal attention of each document of the packed ``[total, heads, head_dim]`` q, k and v (GQA: k and v carry
    fewer heads) to itself."""
    return fa3_causal_varlen_fwd(q, k, v, cu_seq_lens, max_length, scale)[0]
