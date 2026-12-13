# FLA: https://github.com/fla-org/flash-linear-attention/tree/413ad2c655ece57b94bc9ddc51fdbd43cf09d984
# MIT License
#
# Copyright (c) 2023-2026 Songlin Yang, Yu Zhang, Zhiyuan Li
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

# Modified by the team led by @JumbikTank for the Halo Competition.
# Based on https://github.com/Droptops/halo/tree/b836a8e517def39d701e4bad19ccab7738eb7a68
# Integrated as an FLA backend; handle both KV layouts and reject unsupported calls.
"""Droptops' Hopper-safe Triton kernel for fla's scalar-gated ``chunk_bwd_dqkwg`` (dq, dk and dg; Droptops/halo@b836a8e5,
``_nemotron_ssd_bwd_dqkg_kernel``), registered as an fla backend ahead of Halo's torch stand-in for the calls it covers:
a per-token gate, no ``w`` or ``dv``, one value head per key head, scale 1 (Nemotron-H's Mamba scan). Each intra-chunk
product takes a fresh accumulator, which keeps it clear of the SM90 codegen fault fla refuses its own kernel for (#640)."""

import torch
import triton
import triton.language as tl
from fla.backends import BaseBackend, register
from fla.ops.common.backends.tilelang import CommonTileLangBackend
from fla.ops.utils import prepare_chunk_indices

from halo.env import env_flag
from halo.kernels.gated_delta_backward import uses_torch_gated_backward

# Devices the kernel launches on; Triton's CPU interpreter is a test harness, not a device the backend selects.
KERNEL_DEVICE_TYPES = ("cuda",)
# Operand dtypes ``tl.dot`` multiplies on tensor cores into fp32, as fla's kernel does; fp32 operands would round to
# TF32 there, so such a call stays with the torch stand-in.
_DOT_DTYPES = (torch.bfloat16, torch.float16)
_MAX_TILE = 64


@triton.jit(do_not_specialize=["T"])
def _dqkg_kernel(
    q,
    k,
    v,
    g,
    h,
    do,
    dh,
    dq,
    dk,
    dg,
    cu_seqlens,
    chunk_indices,
    T,
    B: tl.constexpr,
    H: tl.constexpr,
    K: tl.constexpr,
    V: tl.constexpr,
    BT: tl.constexpr,
    BK: tl.constexpr,
    BV: tl.constexpr,
    NK: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    STATE_STRIDE_V: tl.constexpr,
    STATE_STRIDE_K: tl.constexpr,
):
    """One (chunk, key block) of one (row, head): ``dq``, ``dk`` and this key block's share of ``dg``. ``h`` is the state
    entering the chunk and ``dh`` the gradient of the state leaving it, each ``[V, K]`` (Droptops' layout, fla's
    ``state_v_first``) or ``[K, V]`` (fla's default) as its strides say; ``g`` is the chunk-local cumulative gate in
    log2 units."""
    i_kt = tl.program_id(0).to(tl.int64)
    i_k = i_kt % NK
    i_t = i_kt // NK
    i_bh = tl.program_id(1).to(tl.int64)
    i_b = i_bh // H
    i_h = i_bh % H

    total = tl.cast(B, tl.int64) * tl.cast(T, tl.int64)
    if IS_VARLEN:
        i_tg = i_t
        i_n = tl.load(chunk_indices + i_t * 2).to(tl.int64)
        i_t = tl.load(chunk_indices + i_t * 2 + 1).to(tl.int64)
        bos = tl.load(cu_seqlens + i_n).to(tl.int64)
        seq_len = tl.load(cu_seqlens + i_n + 1).to(tl.int64) - bos
    else:
        seq_len = tl.cast(T, tl.int64)
        i_tg = i_b * tl.cdiv(seq_len, BT) + i_t
        bos = i_b * seq_len

    q_base = q + (bos * H + i_h) * K
    k_base = k + (bos * H + i_h) * K
    v_base = v + (bos * H + i_h) * V
    do_base = do + (bos * H + i_h) * V
    h_base = h + (i_tg * H + i_h) * (V * K)
    dh_base = dh + (i_tg * H + i_h) * (V * K)
    dq_base = dq + (bos * H + i_h) * K
    dk_base = dk + (bos * H + i_h) * K
    g_base = g + bos * H + i_h
    dg_base = dg + i_k * (total * H) + bos * H + i_h

    o_t = i_t * BT + tl.arange(0, BT)
    m_t = o_t < seq_len
    o_k = i_k * BK + tl.arange(0, BK)
    m_k = o_k < K
    m_qk = m_t[:, None] & m_k[None, :]

    b_dq_off = tl.zeros([BT, BK], dtype=tl.float32)
    b_dk_off = tl.zeros([BT, BK], dtype=tl.float32)
    b_ds = tl.zeros([BT, BT], dtype=tl.float32)
    b_dg_last_h = 0.0
    for i_v in range(tl.cdiv(V, BV)):
        o_v = i_v * BV + tl.arange(0, BV)
        m_v = o_v < V
        m_tv = m_t[:, None] & m_v[None, :]
        m_h = m_v[:, None] & m_k[None, :]
        p_state = o_v[:, None] * STATE_STRIDE_V + o_k[None, :] * STATE_STRIDE_K
        b_v = tl.load(v_base + o_t[:, None] * (H * V) + o_v[None, :], mask=m_tv, other=0.0)
        b_do = tl.load(do_base + o_t[:, None] * (H * V) + o_v[None, :], mask=m_tv, other=0.0)
        b_h = tl.load(h_base + p_state, mask=m_h, other=0.0).to(tl.float32)
        b_dh = tl.load(dh_base + p_state, mask=m_h, other=0.0).to(tl.float32)
        b_dg_last_h += tl.sum(b_h * b_dh)
        b_ds += tl.dot(b_do, tl.trans(b_v))
        b_dq_off += tl.dot(b_do, b_h.to(b_do.dtype))
        b_dk_off += tl.dot(b_v, b_dh.to(b_v.dtype))

    b_g = tl.load(g_base + o_t * H, mask=m_t, other=0.0).to(tl.float32)
    last = tl.minimum(i_t * BT + BT, seq_len) - 1
    b_g_last = tl.load(g_base + last * H).to(tl.float32)

    b_dq_scaled = b_dq_off * tl.math.exp2(b_g)[:, None]
    b_dk_scaled = b_dk_off * tl.where(m_t, tl.math.exp2(b_g_last - b_g), 0.0)[:, None]

    b_q = tl.load(q_base + o_t[:, None] * (H * K) + o_k[None, :], mask=m_qk, other=0.0)
    b_k = tl.load(k_base + o_t[:, None] * (H * K) + o_k[None, :], mask=m_qk, other=0.0)

    b_dg_last = b_dg_last_h * tl.math.exp2(b_g_last) + tl.sum(b_dk_scaled * b_k.to(tl.float32))

    m_a = (o_t[:, None] >= o_t[None, :]) & (m_t[:, None] & m_t[None, :])
    b_ds_g = tl.where(m_a, b_ds * tl.math.exp2(b_g[:, None] - b_g[None, :]), 0.0).to(b_k.dtype)

    b_dq = b_dq_scaled + tl.dot(b_ds_g, b_k)
    b_dk = b_dk_scaled + tl.dot(tl.trans(b_ds_g), b_q)

    b_dg = tl.sum(b_dq * b_q.to(tl.float32), axis=1) - tl.sum(b_dk * b_k.to(tl.float32), axis=1)
    b_dg = tl.where(o_t < last, b_dg, b_dg + b_dg_last)

    tl.store(dq_base + o_t[:, None] * (H * K) + o_k[None, :], b_dq.to(dq.dtype.element_ty), mask=m_qk)
    tl.store(dk_base + o_t[:, None] * (H * K) + o_k[None, :], b_dk.to(dk.dtype.element_ty), mask=m_qk)
    tl.store(dg_base + o_t * H, b_dg, mask=m_t)


def chunk_bwd_dqkg_triton(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    do: torch.Tensor,
    h: torch.Tensor,
    dh: torch.Tensor,
    w: torch.Tensor | None = None,
    g: torch.Tensor | None = None,
    g_gamma: torch.Tensor | None = None,
    dv: torch.Tensor | None = None,
    scale: float | None = None,
    state_v_first: bool = False,
    cu_seqlens: torch.LongTensor | None = None,
    chunk_size: int = 64,
    chunk_indices: torch.LongTensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, None, torch.Tensor]:
    """fla's ``chunk_bwd_dqkwg`` signature and outputs ``(dq, dk, None, dg)`` for the calls
    :class:`TritonScalarGatedBackend` accepts: ``dq``/``dk`` in the input dtype, ``dg`` in fp32 per key block, summed."""
    del w, g_gamma, dv, scale
    batch, length, heads, key_dim = q.shape
    value_dim = v.shape[-1]
    if chunk_indices is None and cu_seqlens is not None:
        chunk_indices = prepare_chunk_indices(cu_seqlens, chunk_size)
    block_k = min(max(triton.next_power_of_2(key_dim), 16), _MAX_TILE)
    block_v = min(max(triton.next_power_of_2(value_dim), 16), _MAX_TILE)
    key_blocks = triton.cdiv(key_dim, block_k)
    chunks = triton.cdiv(length, chunk_size) if cu_seqlens is None else len(chunk_indices)
    q, k, v, do, g, h, dh = (t.contiguous() for t in (q, k, v, do, g, h, dh))
    dq, dk = torch.empty_like(q), torch.empty_like(k)
    dg = torch.empty(key_blocks, *g.shape, dtype=torch.float32, device=g.device)
    _dqkg_kernel[(key_blocks * chunks, batch * heads)](
        q,
        k,
        v,
        g,
        h,
        do,
        dh,
        dq,
        dk,
        dg,
        q if cu_seqlens is None else cu_seqlens,
        q if chunk_indices is None else chunk_indices,
        length,
        B=batch,
        H=heads,
        K=key_dim,
        V=value_dim,
        BT=chunk_size,
        BK=block_k,
        BV=block_v,
        NK=key_blocks,
        IS_VARLEN=cu_seqlens is not None,
        STATE_STRIDE_V=key_dim if state_v_first else 1,
        STATE_STRIDE_K=1 if state_v_first else value_dim,
        num_warps=4,
        num_stages=2,
    )
    return dq, dk, None, dg.sum(0)


def _refusal(q, k, v, do, w, g, g_gamma, dv, scale, chunk_size) -> str | None:
    """Why the kernel leaves a call to the next backend, or None where it takes it."""
    if env_flag("HALO_FLA_TORCH_GATED_BACKWARD", False):
        return "HALO_FLA_TORCH_GATED_BACKWARD=1 keeps the torch stand-in"
    if g is None or g_gamma is not None:
        return "the Triton dq/dk/dg kernel covers the per-token gate only"
    if w is not None or dv is not None:
        return "the Triton dq/dk/dg kernel has no delta-rule (w, dv) term"
    if v.shape[2] != q.shape[2]:
        return "the Triton dq/dk/dg kernel takes one value head per key head"
    if scale != 1.0:
        return "the Triton dq/dk/dg kernel applies no scale: it takes scale 1 only"
    if not uses_torch_gated_backward():
        return "fla runs its own Triton kernel on this device and Triton release"
    if q.device.type not in KERNEL_DEVICE_TYPES:
        return f"the Triton dq/dk/dg kernel runs on {', '.join(KERNEL_DEVICE_TYPES)}"
    if q.dtype not in _DOT_DTYPES or {t.dtype for t in (k, v, do)} != {q.dtype}:
        return "the Triton dq/dk/dg kernel multiplies 16-bit q, k, v and do on tensor cores"
    if chunk_size < 16 or chunk_size & (chunk_size - 1):
        return "the Triton dq/dk/dg kernel tiles a chunk of a power of two from 16 tokens"
    return None


class TritonScalarGatedBackend(BaseBackend):
    """fla backend for ``chunk_bwd_dqkwg``: Droptops' kernel, between fla's TileLang backend and Halo's torch one."""

    backend_type = "halo_triton"
    priority = CommonTileLangBackend.priority + 1

    def chunk_bwd_dqkwg_verifier(
        self, q, k, v, do, h, dh, w=None, g=None, g_gamma=None, dv=None, scale=None, chunk_size=64, **kwargs
    ):
        reason = _refusal(q, k, v, do, w, g, g_gamma, dv, scale, chunk_size)
        return reason is None, reason

    chunk_bwd_dqkwg = staticmethod(chunk_bwd_dqkg_triton)


def register_triton_scalar_gated_backward() -> None:
    """Idempotent: fla's ``common`` registry keys a backend by its type."""
    register("common")(TritonScalarGatedBackend)
