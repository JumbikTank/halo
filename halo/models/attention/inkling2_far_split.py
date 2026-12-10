"""Inkling 2's full-attention layers past their relative extent: the relative bias reaches keys less than
``rel_extent`` back, so the keys further back take plain causal attention. FlexAttention keeps the band within the
extent (with the bias), FlashAttention 3 runs the far part (query ``i`` over keys ``0..i - extent``, a square causal
problem once the queries shift by the extent), and the two merge with the sink by log-sum-exp. Splitting the far part
off to FA3 follows Rooster-Cogburn77's opt-inkling entry; this is our own implementation."""

from __future__ import annotations

import functools

import torch

from halo.env import env_flag

FAR_SPLIT_ENV = "HALO_INKLING2_FAR_SPLIT"
# Set on the forward's ``position_ids``: whether every row is one document (positions 0..L-1).
_ONE_DOCUMENT_ATTR = "_inkling2_one_document"


@functools.cache
def _fa3_ops():
    try:
        import flash_attn_3._C  # noqa: F401, PLC0415 — registers torch.ops.flash_attn_3; Hopper images only
    except ImportError:
        return None
    return torch.ops.flash_attn_3


def _one_document_rows(position_ids: torch.Tensor) -> bool:
    cached = getattr(position_ids, _ONE_DOCUMENT_ATTR, None)
    if cached is None:
        expected = torch.arange(position_ids.shape[-1], device=position_ids.device)
        cached = bool((position_ids == expected).all())
        setattr(position_ids, _ONE_DOCUMENT_ATTR, cached)
    return cached


def far_split_applies(query: torch.Tensor, extent: int, attention_mask, position_ids: torch.Tensor) -> bool:
    """A full-attention call splits on Hopper with FA3 when its rows reach at least twice the extent and each row is
    one unpadded document, unless ``HALO_INKLING2_FAR_SPLIT=0``."""
    if query.device.type != "cuda" or query.dtype not in (torch.bfloat16, torch.float16):
        return False
    if query.shape[2] < 2 * extent or attention_mask is not None or not env_flag(FAR_SPLIT_ENV, default=True):
        return False
    if torch.cuda.get_device_capability(query.device)[0] != 9 or _fa3_ops() is None:
        return False
    return _one_document_rows(position_ids)


class FA3Far:
    """Causal attention over equal-length segments (``[segments * length, heads, dim]``, GQA allowed) through
    ``torch.ops.flash_attn_3``: ``forward`` gives ``(out, lse [heads, total])``, ``backward`` ``(dq, dk, dv)`` from
    any output and normalizer."""

    @staticmethod
    def forward(q, k, v, cu_seq_lens, length: int, scale: float):
        out, lse, *_ = _fa3_ops().fwd(
            q,
            k,
            v,
            cu_seqlens_q=cu_seq_lens,
            cu_seqlens_k=cu_seq_lens,
            max_seqlen_q=length,
            max_seqlen_k=length,
            softmax_scale=scale,
            is_causal=True,
            num_splits=1,
        )
        return out, lse

    @staticmethod
    def backward(grad_out, q, k, v, out, lse, cu_seq_lens, length: int, scale: float):
        dq, dk, dv = torch.empty_like(q), torch.empty_like(k), torch.empty_like(v)
        _fa3_ops().bwd(
            grad_out.contiguous(),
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
            max_seqlen_q=length,
            max_seqlen_k=length,
            softmax_scale=scale,
            is_causal=True,
        )
        return dq, dk, dv


def _far_operands(q, k, v, extent: int):
    """``[B, H, L, D]`` q and ``[B, KV, L, D]`` k, v as the far problem's packed ``[B * n, heads, D]`` segments."""
    batch, _, length, dim = q.shape
    n = length - extent
    pack = lambda t: t.transpose(1, 2).reshape(batch * n, t.shape[1], dim)  # noqa: E731
    cu_seq_lens = torch.arange(0, (batch + 1) * n, n, device=q.device, dtype=torch.int32)
    return pack(q[:, :, extent:]), pack(k[:, :, :n]), pack(v[:, :, :n]), cu_seq_lens, n


def _unpack(t: torch.Tensor, batch: int) -> torch.Tensor:
    """``[B * n, H, D]`` -> ``[B, H, n, D]``."""
    return t.view(batch, -1, *t.shape[1:]).transpose(1, 2)


def _wide(t: torch.Tensor) -> torch.Tensor:
    """fp32, or the input's own dtype where it is wider."""
    return t.to(torch.promote_types(t.dtype, torch.float32))


class _FarMerge(torch.autograd.Function):
    """The far part's backward takes the merged output and normalizer (with the sink), as ring attention does: FA3
    then computes each far score's softmax against every key and the sink, which is the exact gradient, so no gradient
    of a partial normalizer is needed. The band's output and normalizer take their gradient through FlexAttention's
    own."""

    @staticmethod
    def forward(ctx, out_band, lse_band, q, k, v, sink, scale, extent, far):
        batch = q.shape[0]
        qf, kf, vf, cu_seq_lens, n = _far_operands(q, k, v, extent)
        out_far, lse_far = far.forward(qf, kf, vf, cu_seq_lens, n, scale)
        out_far = _wide(_unpack(out_far, batch))
        lse_far = lse_far.view(-1, batch, n).permute(1, 0, 2)
        lse = lse_band.clone()
        lse[..., extent:] = torch.logaddexp(lse_band[..., extent:], lse_far)
        total = torch.logaddexp(lse, sink)
        out = _wide(out_band) * torch.exp(lse_band - total).unsqueeze(-1)
        out[..., extent:, :] += out_far * torch.exp(lse_far - total[..., extent:]).unsqueeze(-1)
        out = out.to(q.dtype)
        ctx.save_for_backward(out_band, lse_band, q, k, v, sink, out, total)
        ctx.scale, ctx.extent, ctx.far = scale, extent, far
        return out

    @staticmethod
    def backward(ctx, grad):
        out_band, lse_band, q, k, v, sink, out, total = ctx.saved_tensors
        extent, batch = ctx.extent, q.shape[0]
        grad32, out32 = _wide(grad), _wide(out)
        band_share = torch.exp(lse_band - total)
        row_dot = (grad32 * out32).sum(-1)
        grad_out_band = (grad32 * band_share.unsqueeze(-1)).to(out_band.dtype)
        grad_lse_band = band_share * ((grad32 * _wide(out_band)).sum(-1) - row_dot)
        grad_sink = -torch.exp(sink - total) * row_dot
        qf, kf, vf, cu_seq_lens, n = _far_operands(q, k, v, extent)
        grad_far = grad[..., extent:, :].transpose(1, 2).reshape(qf.shape)
        out_far = out[..., extent:, :].transpose(1, 2).reshape(qf.shape)
        lse_far = total[..., extent:].permute(1, 0, 2).reshape(total.shape[1], -1).contiguous()
        dqf, dkf, dvf = ctx.far.backward(grad_far, qf, kf, vf, out_far, lse_far, cu_seq_lens, n, ctx.scale)
        dq, dk, dv = torch.zeros_like(q), torch.zeros_like(k), torch.zeros_like(v)
        dq[:, :, extent:] = _unpack(dqf, batch)
        dk[:, :, :n] = _unpack(dkf, batch)
        dv[:, :, :n] = _unpack(dvf, batch)
        return grad_out_band, grad_lse_band, dq, dk, dv, grad_sink, None, None, None


def merge_far_attention(out_band, lse_band, q, k, v, sink, scale: float, extent: int, far=FA3Far) -> torch.Tensor:
    """``out_band`` ``[B, H, L, D]`` and ``lse_band`` ``[B, H, L]`` (fp32) of the band within ``extent``, merged with
    the far part of ``q`` ``[B, H, L, D]`` over ``k``/``v`` ``[B, KV, L, D]`` and the ``sink`` logits ``[B, H, L]``:
    the full attention's output, its sink share applied."""
    return _FarMerge.apply(out_band, lse_band, q, k, v, sink, scale, extent, far)
