# Modified by the team led by @JumbikTank for the Halo Competition.
# Based on https://github.com/Droptops/halo/tree/2bc384430f03e530a1c4c8e047477365a9809b3f
# Adapted discretization, D skip and grouped gated RMSNorm for Halo’s FLA scan.
"""Droptops' fused Triton kernels around Nemotron-H's Mamba-2 scan (Droptops/halo@2bc38443, nemotron_mamba2_ssd.py): the
discretization (dt bias, softplus, clamp, ``v = x dt``, ``g = A dt``), the ``D x`` skip and the grouped gated RMSNorm,
each backward atomic-free (fixed per-program partial sums, then one sum). Each rounds where Halo's eager region does, so
the forwards match it up to fp32 rounding of exp, log, rsqrt and sums (the skip: bit for bit), the backwards up to
fp32 summation order and one bf16 rounding of each of a sum's two terms (the input's gradient)."""

import math

import torch
import triton
import triton.language as tl

# Devices the kernels launch on; Triton's CPU interpreter is a test harness, not a device a model selects.
KERNEL_DEVICE_TYPES = ("cuda",)
# The rounding each storage dtype applies, as a constexpr the kernels branch on.
_KINDS = {torch.float32: 0, torch.bfloat16: 1, torch.float16: 2}
# Tokens per tile, and tokens (rows of the norm) per backward program: each program writes one partial sum per head
# (feature), and a torch sum over programs finishes the reduction, the same order on every run.
_BLOCK_T = 16
_ROWS_PER_PROGRAM = 64
_NORM_ROWS_PER_PROGRAM = 16


@triton.jit
def _round(x, KIND: tl.constexpr):
    """fp32 ``x`` rounded to nearest-even in KIND's dtype and back (0 fp32, 1 bf16, 2 fp16). bf16 by bit arithmetic,
    which the GPU and Triton's interpreter (it truncates a bf16 cast) take alike; NaN stays NaN."""
    if KIND == 1:
        bits = x.to(tl.uint32, bitcast=True)
        bits = (bits + 0x7FFF + ((bits >> 16) & 1)) & 0xFFFF0000
        x = tl.where(x != x, x, bits.to(tl.float32, bitcast=True))
    elif KIND == 2:
        x = x.to(tl.float16).to(tl.float32)
    return x


@triton.jit
def _time_step(
    dt,
    dt_bias,
    tokens,
    mask,
    i_h,
    stride_dt,
    dt_min,
    dt_max,
    DT_KIND: tl.constexpr,
    SOFTPLUS: tl.constexpr,
    HAS_UPPER: tl.constexpr,
):
    """Eager's ``clamp(softplus(dt + dt_bias.to(dt.dtype)), *dt_limit).float()`` on a tile of tokens of one head, each
    step rounded to dt's dtype as eager's: the biased step, softplus' output and the clamped step."""
    raw = tl.load(dt + tokens * stride_dt + i_h, mask=mask, other=0.0).to(tl.float32)
    u = _round(raw + _round(tl.load(dt_bias + i_h).to(tl.float32), DT_KIND), DT_KIND)
    if SOFTPLUS:
        e = tl.exp(u)
        w = 1.0 + e
        # log1p(e): log(1 + e) * e / ((1 + e) - 1) is exact to a few ulp where 1 + e rounds; e alone where it is 1.
        log1p = tl.where(w == 1.0, e, tl.log(w) * (e / (w - 1.0)))
        # torch's softplus (beta 1) returns its input past a threshold of 20.
        sp = _round(tl.where(u > 20.0, u, log1p), DT_KIND)
    else:
        sp = u
    clamped = tl.maximum(sp, dt_min, propagate_nan=tl.PropagateNan.ALL)
    if HAS_UPPER:
        clamped = tl.minimum(clamped, dt_max, propagate_nan=tl.PropagateNan.ALL)
        inside = (sp >= dt_min) & (sp <= dt_max)
    else:
        inside = sp >= dt_min
    return u, inside, _round(clamped, DT_KIND)


@triton.jit(do_not_specialize=["n_tokens", "dt_min", "dt_max"])
def _discretize_fwd_kernel(
    x,
    dt,
    A,
    dt_bias,
    v,
    g,
    n_tokens,
    stride_x_t,
    stride_x_h,
    stride_dt,
    dt_min,
    dt_max,
    H: tl.constexpr,
    P: tl.constexpr,
    BLOCK_P: tl.constexpr,
    BLOCK_T: tl.constexpr,
    DT_KIND: tl.constexpr,
    V_KIND: tl.constexpr,
    SOFTPLUS: tl.constexpr,
    HAS_UPPER: tl.constexpr,
):
    i_h = tl.program_id(1)
    tokens = (tl.program_id(0) * BLOCK_T + tl.arange(0, BLOCK_T)).to(tl.int64)
    m_t = tokens < n_tokens
    _, _, step = _time_step(dt, dt_bias, tokens, m_t, i_h, stride_dt, dt_min, dt_max, DT_KIND, SOFTPLUS, HAS_UPPER)
    tl.store(g + tokens * H + i_h, tl.load(A + i_h).to(tl.float32) * step, mask=m_t)
    cols = tl.arange(0, BLOCK_P)
    m = m_t[:, None] & (cols < P)[None, :]
    xs = tl.load(x + tokens[:, None] * stride_x_t + i_h * stride_x_h + cols[None, :], mask=m, other=0.0)
    out = _round(xs.to(tl.float32) * step[:, None], V_KIND)
    tl.store(v + tokens[:, None] * (H * P) + i_h * P + cols[None, :], out, mask=m)


@triton.jit(do_not_specialize=["n_tokens", "dt_min", "dt_max"])
def _discretize_bwd_kernel(
    x,
    dt,
    A,
    dt_bias,
    dv,
    dg,
    dx,
    ddt,
    partial_dA,
    partial_dbias,
    n_tokens,
    stride_x_t,
    stride_x_h,
    stride_dt,
    stride_dv_t,
    stride_dv_h,
    dt_min,
    dt_max,
    H: tl.constexpr,
    P: tl.constexpr,
    BLOCK_P: tl.constexpr,
    BLOCK_T: tl.constexpr,
    ROWS: tl.constexpr,
    DT_KIND: tl.constexpr,
    X_KIND: tl.constexpr,
    SOFTPLUS: tl.constexpr,
    HAS_UPPER: tl.constexpr,
):
    """Eager autograd's chain per token and head: the step's fp32 gradient ``sum(dv x) + dg A``, rounded to dt's dtype
    (``.float()``), masked outside the clamp, through softplus (rounded again); ``dx = dv step``. ``dA`` and
    ``dt_bias``'s gradient leave one partial sum per program."""
    pid = tl.program_id(0)
    i_h = tl.program_id(1)
    a = tl.load(A + i_h).to(tl.float32)
    cols = tl.arange(0, BLOCK_P)
    m_p = cols < P
    acc_dA = 0.0
    acc_dbias = 0.0
    for start in range(0, ROWS, BLOCK_T):
        tokens = (pid * ROWS + start + tl.arange(0, BLOCK_T)).to(tl.int64)
        m_t = tokens < n_tokens
        m = m_t[:, None] & m_p[None, :]
        u, inside, step = _time_step(
            dt, dt_bias, tokens, m_t, i_h, stride_dt, dt_min, dt_max, DT_KIND, SOFTPLUS, HAS_UPPER
        )
        xs = tl.load(x + tokens[:, None] * stride_x_t + i_h * stride_x_h + cols[None, :], mask=m, other=0.0)
        dvs = tl.load(dv + tokens[:, None] * stride_dv_t + i_h * stride_dv_h + cols[None, :], mask=m, other=0.0)
        xs, dvs = xs.to(tl.float32), dvs.to(tl.float32)
        dgs = tl.load(dg + tokens * H + i_h, mask=m_t, other=0.0).to(tl.float32)
        grad = _round(tl.sum(dvs * xs, axis=1) + dgs * a, DT_KIND)
        grad = tl.where(inside, grad, 0.0)
        if SOFTPLUS:
            z = tl.exp(u)
            grad = _round(tl.where(u > 20.0, grad, grad * z / (z + 1.0)), DT_KIND)
        tl.store(ddt + tokens * H + i_h, grad, mask=m_t)
        tl.store(dx + tokens[:, None] * (H * P) + i_h * P + cols[None, :], _round(dvs * step[:, None], X_KIND), mask=m)
        acc_dA += tl.sum(tl.where(m_t, dgs * step, 0.0))
        acc_dbias += tl.sum(tl.where(m_t, grad, 0.0))
    tl.store(partial_dA + pid * H + i_h, acc_dA)
    tl.store(partial_dbias + pid * H + i_h, acc_dbias)


def _token_rows(tensor: torch.Tensor) -> torch.Tensor:
    """``[B, L, ...]`` as ``[B * L, ...]`` with a unit last stride: a view where the strides allow."""
    rows = tensor.reshape(-1, *tensor.shape[2:])
    return rows if rows.stride(-1) == 1 else rows.contiguous()


def _kind(dtype: torch.dtype) -> int:
    if dtype not in _KINDS:
        raise TypeError(f"the Nemotron-H Mamba kernels take fp32, bf16 or fp16, not {dtype}")
    return _KINDS[dtype]


def _program_count(tokens: int, rows: int) -> int:
    return max(triton.cdiv(tokens, rows), 1)


class _Discretize(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, dt, A, dt_bias, softplus: bool, dt_min: float, dt_max: float, v_dtype: torch.dtype):
        batch, length, heads, head_dim = x.shape
        tokens = batch * length
        x_rows, dt_rows = _token_rows(x), _token_rows(dt)
        v = torch.empty(batch, length, heads, head_dim, dtype=v_dtype, device=x.device)
        g = torch.empty(batch, length, heads, dtype=torch.float32, device=x.device)
        has_upper = math.isfinite(dt_max)
        if tokens:
            _discretize_fwd_kernel[(triton.cdiv(tokens, _BLOCK_T), heads)](
                x_rows,
                dt_rows,
                A,
                dt_bias,
                v,
                g,
                tokens,
                x_rows.stride(0),
                x_rows.stride(1),
                dt_rows.stride(0),
                dt_min,
                dt_max if has_upper else 0.0,
                H=heads,
                P=head_dim,
                BLOCK_P=triton.next_power_of_2(head_dim),
                BLOCK_T=_BLOCK_T,
                DT_KIND=_kind(dt.dtype),
                V_KIND=_kind(v_dtype),
                SOFTPLUS=softplus,
                HAS_UPPER=has_upper,
                num_warps=4,
            )
        ctx.save_for_backward(x_rows, dt_rows, A, dt_bias)
        ctx.shapes = x.shape, dt.shape
        ctx.limits = softplus, dt_min, dt_max, has_upper
        return v, g

    @staticmethod
    def backward(ctx, dv, dg):
        x_rows, dt_rows, A, dt_bias = ctx.saved_tensors
        (batch, length, heads, head_dim), dt_shape = ctx.shapes
        softplus, dt_min, dt_max, has_upper = ctx.limits
        tokens = batch * length
        dv_rows = _token_rows(dv)
        dg_rows = _token_rows(dg).contiguous()
        dx = torch.empty(tokens, heads, head_dim, dtype=x_rows.dtype, device=x_rows.device)
        ddt = torch.empty(tokens, heads, dtype=dt_rows.dtype, device=dt_rows.device)
        programs = _program_count(tokens, _ROWS_PER_PROGRAM)
        partial_dA = torch.zeros(programs, heads, dtype=torch.float32, device=x_rows.device)
        partial_dbias = torch.zeros_like(partial_dA)
        if tokens:
            _discretize_bwd_kernel[(programs, heads)](
                x_rows,
                dt_rows,
                A,
                dt_bias,
                dv_rows,
                dg_rows,
                dx,
                ddt,
                partial_dA,
                partial_dbias,
                tokens,
                x_rows.stride(0),
                x_rows.stride(1),
                dt_rows.stride(0),
                dv_rows.stride(0),
                dv_rows.stride(1),
                dt_min,
                dt_max if has_upper else 0.0,
                H=heads,
                P=head_dim,
                BLOCK_P=triton.next_power_of_2(head_dim),
                BLOCK_T=_BLOCK_T,
                ROWS=_ROWS_PER_PROGRAM,
                DT_KIND=_kind(dt_rows.dtype),
                X_KIND=_kind(x_rows.dtype),
                SOFTPLUS=softplus,
                HAS_UPPER=has_upper,
                num_warps=4,
            )
        # Eager sums dt_bias' gradient in dt's dtype (the bias is cast to it), A's in fp32.
        dbias = partial_dbias.sum(0).to(dt_rows.dtype).to(dt_bias.dtype)
        dA = partial_dA.sum(0).to(A.dtype)
        dx = dx.view(batch, length, heads, head_dim)
        return dx, ddt.view(dt_shape), dA, dbias, None, None, None, None


def mamba2_discretize(
    hidden_states: torch.Tensor,
    dt: torch.Tensor,
    A: torch.Tensor,
    dt_bias: torch.Tensor,
    dt_softplus: bool,
    dt_limit: tuple[float, float],
    v_dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor]:
    """``(v, g)`` for FLA's scalar-gated scan from ``hidden_states [B, L, H, P]`` and ``dt [B, L, H]``: ``v = x step``
    in ``v_dtype`` and the fp32 log-decay ``g = A step``, ``step`` as :func:`_time_step` derives it."""
    return _Discretize.apply(
        hidden_states, dt, A, dt_bias, bool(dt_softplus), float(dt_limit[0]), float(dt_limit[1]), v_dtype
    )


@triton.jit(do_not_specialize=["n_tokens"])
def _skip_fwd_kernel(
    o,
    x,
    D,
    out,
    n_tokens,
    stride_x_t,
    stride_x_h,
    H: tl.constexpr,
    P: tl.constexpr,
    BLOCK_P: tl.constexpr,
    BLOCK_T: tl.constexpr,
):
    """``o.float() + D.float() * x.float()``, the product and the sum each rounded: the launch turns off FMA contraction,
    which would round once."""
    i_h = tl.program_id(1)
    tokens = (tl.program_id(0) * BLOCK_T + tl.arange(0, BLOCK_T)).to(tl.int64)
    cols = tl.arange(0, BLOCK_P)
    m = (tokens < n_tokens)[:, None] & (cols < P)[None, :]
    dense = tokens[:, None] * (H * P) + i_h * P + cols[None, :]
    os_ = tl.load(o + dense, mask=m, other=0.0).to(tl.float32)
    xs = tl.load(x + tokens[:, None] * stride_x_t + i_h * stride_x_h + cols[None, :], mask=m, other=0.0)
    tl.store(out + dense, os_ + tl.load(D + i_h).to(tl.float32) * xs.to(tl.float32), mask=m)


@triton.jit(do_not_specialize=["n_tokens"])
def _skip_bwd_kernel(
    dout,
    x,
    D,
    dx,
    partial_dD,
    n_tokens,
    stride_x_t,
    stride_x_h,
    H: tl.constexpr,
    P: tl.constexpr,
    BLOCK_P: tl.constexpr,
    BLOCK_T: tl.constexpr,
    ROWS: tl.constexpr,
    X_KIND: tl.constexpr,
):
    pid = tl.program_id(0)
    i_h = tl.program_id(1)
    d = tl.load(D + i_h).to(tl.float32)
    cols = tl.arange(0, BLOCK_P)
    acc = 0.0
    for start in range(0, ROWS, BLOCK_T):
        tokens = (pid * ROWS + start + tl.arange(0, BLOCK_T)).to(tl.int64)
        m = (tokens < n_tokens)[:, None] & (cols < P)[None, :]
        dense = tokens[:, None] * (H * P) + i_h * P + cols[None, :]
        grad = tl.load(dout + dense, mask=m, other=0.0).to(tl.float32)
        xs = tl.load(x + tokens[:, None] * stride_x_t + i_h * stride_x_h + cols[None, :], mask=m, other=0.0)
        tl.store(dx + dense, _round(grad * d, X_KIND), mask=m)
        acc += tl.sum(grad * xs.to(tl.float32))
    tl.store(partial_dD + pid * H + i_h, acc)


class _SkipAdd(torch.autograd.Function):
    @staticmethod
    def forward(ctx, o, x, D):
        batch, length, heads, head_dim = x.shape
        tokens = batch * length
        o_rows, x_rows = _token_rows(o).contiguous(), _token_rows(x)
        out = torch.empty(
            batch, length, heads, head_dim, dtype=torch.promote_types(D.dtype, torch.float32), device=x.device
        )
        if tokens:
            _skip_fwd_kernel[(triton.cdiv(tokens, _BLOCK_T), heads)](
                o_rows,
                x_rows,
                D,
                out,
                tokens,
                x_rows.stride(0),
                x_rows.stride(1),
                H=heads,
                P=head_dim,
                BLOCK_P=triton.next_power_of_2(head_dim),
                BLOCK_T=_BLOCK_T,
                num_warps=4,
                enable_fp_fusion=False,
            )
        ctx.save_for_backward(x_rows, D)
        ctx.shape = x.shape
        return out

    @staticmethod
    def backward(ctx, dout):
        x_rows, D = ctx.saved_tensors
        batch, length, heads, head_dim = ctx.shape
        tokens = batch * length
        dout = dout.contiguous()
        dx = torch.empty(batch, length, heads, head_dim, dtype=x_rows.dtype, device=x_rows.device)
        programs = _program_count(tokens, _ROWS_PER_PROGRAM)
        partial_dD = torch.zeros(programs, heads, dtype=torch.float32, device=x_rows.device)
        if tokens:
            _skip_bwd_kernel[(programs, heads)](
                dout,
                x_rows,
                D,
                dx,
                partial_dD,
                tokens,
                x_rows.stride(0),
                x_rows.stride(1),
                H=heads,
                P=head_dim,
                BLOCK_P=triton.next_power_of_2(head_dim),
                BLOCK_T=_BLOCK_T,
                ROWS=_ROWS_PER_PROGRAM,
                X_KIND=_kind(x_rows.dtype),
                num_warps=4,
            )
        # ``o`` takes the incoming gradient; autograd rounds it to o's dtype, as eager's ``o.float()`` does.
        return dout, dx, partial_dD.sum(0).to(D.dtype)


def mamba2_skip_add(output: torch.Tensor, hidden_states: torch.Tensor, D: torch.Tensor) -> torch.Tensor:
    """Eager's ``output.float() + D[..., None] * hidden_states.float()`` over ``[B, L, H, P]``, bit for bit."""
    return _SkipAdd.apply(output, hidden_states, D)


@triton.jit(do_not_specialize=["n_rows", "eps"])
def _gated_norm_fwd_kernel(
    x,
    gate,
    weight,
    out,
    rstd,
    n_rows,
    eps,
    stride_x,
    stride_gate,
    GROUPS: tl.constexpr,
    GROUP: tl.constexpr,
    BLOCK: tl.constexpr,
    HAS_GATE: tl.constexpr,
    Y_KIND: tl.constexpr,
    OUT_KIND: tl.constexpr,
):
    """One group of one row: upstream's ``x silu(gate)`` normalized over the group, rounded to x's dtype, times the
    weight and rounded to the output's."""
    row = tl.program_id(0).to(tl.int64)
    group = tl.program_id(1)
    cols = tl.arange(0, BLOCK)
    m = cols < GROUP
    feature = group * GROUP + cols
    h = tl.load(x + row * stride_x + feature, mask=m, other=0.0).to(tl.float32)
    if HAS_GATE:
        z = tl.load(gate + row * stride_gate + feature, mask=m, other=0.0).to(tl.float32)
        h = h * (z / (1.0 + tl.exp(-z)))
    r = tl.rsqrt(tl.sum(h * h, axis=0) / GROUP + eps)
    tl.store(rstd + row * GROUPS + group, r)
    y = _round(h * r, Y_KIND)
    w = tl.load(weight + feature, mask=m, other=0.0).to(tl.float32)
    tl.store(out + row * (GROUPS * GROUP) + feature, _round(w * y, OUT_KIND), mask=m)


@triton.jit(do_not_specialize=["n_rows"])
def _gated_norm_bwd_kernel(
    x,
    gate,
    weight,
    rstd,
    dout,
    dx,
    dgate,
    partial_dw,
    n_rows,
    stride_x,
    stride_gate,
    GROUPS: tl.constexpr,
    GROUP: tl.constexpr,
    BLOCK: tl.constexpr,
    ROWS: tl.constexpr,
    HAS_GATE: tl.constexpr,
    Y_KIND: tl.constexpr,
    X_KIND: tl.constexpr,
    GATE_KIND: tl.constexpr,
):
    pid = tl.program_id(0)
    group = tl.program_id(1)
    cols = tl.arange(0, BLOCK)
    feature = group * GROUP + cols
    m_f = cols < GROUP
    w = tl.load(weight + feature, mask=m_f, other=0.0).to(tl.float32)
    acc_dw = tl.zeros([BLOCK], dtype=tl.float32)
    for i in range(ROWS):
        row = (pid * ROWS + i).to(tl.int64)
        valid = row < n_rows
        m = m_f & valid
        xs = tl.load(x + row * stride_x + feature, mask=m, other=0.0).to(tl.float32)
        grad = tl.load(dout + row * (GROUPS * GROUP) + feature, mask=m, other=0.0).to(tl.float32)
        r = tl.load(rstd + row * GROUPS + group, mask=valid, other=0.0)
        if HAS_GATE:
            z = tl.load(gate + row * stride_gate + feature, mask=m, other=0.0).to(tl.float32)
            sig = 1.0 / (1.0 + tl.exp(-z))
            silu = z / (1.0 + tl.exp(-z))
            h = xs * silu
        else:
            h = xs
        y = h * r
        acc_dw += grad * _round(y, Y_KIND)
        dy = grad * w
        dh = r * (dy - y * (tl.sum(dy * y, axis=0) / GROUP))
        if HAS_GATE:
            tl.store(dx + row * (GROUPS * GROUP) + feature, _round(dh * silu, X_KIND), mask=m)
            dsilu = sig * (1.0 + z * (1.0 - sig))
            tl.store(dgate + row * (GROUPS * GROUP) + feature, _round(dh * xs * dsilu, GATE_KIND), mask=m)
        else:
            tl.store(dx + row * (GROUPS * GROUP) + feature, _round(dh, X_KIND), mask=m)
    tl.store(partial_dw + pid * (GROUPS * GROUP) + feature, acc_dw, mask=m_f)


class _GatedNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, hidden_states, gate, weight, group_size: int, eps: float):
        features = hidden_states.shape[-1]
        x = hidden_states.reshape(-1, features)
        x = x if x.stride(-1) == 1 else x.contiguous()
        rows, groups = x.shape[0], features // group_size
        z = x if gate is None else gate.reshape(-1, features)
        z = z if z.stride(-1) == 1 else z.contiguous()
        out_dtype = torch.promote_types(weight.dtype, hidden_states.dtype)
        out = torch.empty(rows, features, dtype=out_dtype, device=x.device)
        rstd = torch.empty(rows, groups, dtype=torch.float32, device=x.device)
        block = triton.next_power_of_2(group_size)
        if rows:
            _gated_norm_fwd_kernel[(rows, groups)](
                x,
                z,
                weight,
                out,
                rstd,
                rows,
                eps,
                x.stride(0),
                z.stride(0),
                GROUPS=groups,
                GROUP=group_size,
                BLOCK=block,
                HAS_GATE=gate is not None,
                Y_KIND=_kind(hidden_states.dtype),
                OUT_KIND=_kind(out_dtype),
                num_warps=4 if block <= 512 else 8,
            )
        ctx.save_for_backward(x, None if gate is None else z, weight, rstd)
        ctx.shape, ctx.group_size = hidden_states.shape, group_size
        ctx.gate_dtype = None if gate is None else gate.dtype
        return out.view(*hidden_states.shape[:-1], features)

    @staticmethod
    def backward(ctx, dout):
        x, z, weight, rstd = ctx.saved_tensors
        rows, features = x.shape
        group_size = ctx.group_size
        groups = features // group_size
        dout = dout.reshape(rows, features).contiguous()
        dx = torch.empty(rows, features, dtype=x.dtype, device=x.device)
        dgate = None if z is None else torch.empty(rows, features, dtype=ctx.gate_dtype, device=x.device)
        programs = _program_count(rows, _NORM_ROWS_PER_PROGRAM)
        partial_dw = torch.zeros(programs, features, dtype=torch.float32, device=x.device)
        block = triton.next_power_of_2(group_size)
        if rows:
            _gated_norm_bwd_kernel[(programs, groups)](
                x,
                x if z is None else z,
                weight,
                rstd,
                dout,
                dx,
                dx if dgate is None else dgate,
                partial_dw,
                rows,
                x.stride(0),
                x.stride(0) if z is None else z.stride(0),
                GROUPS=groups,
                GROUP=group_size,
                BLOCK=block,
                ROWS=_NORM_ROWS_PER_PROGRAM,
                HAS_GATE=z is not None,
                Y_KIND=_kind(x.dtype),
                X_KIND=_kind(x.dtype),
                GATE_KIND=_kind(x.dtype if z is None else z.dtype),
                num_warps=4 if block <= 512 else 8,
            )
        dgate = None if dgate is None else dgate.view(ctx.shape)
        return dx.view(ctx.shape), dgate, partial_dw.sum(0).to(weight.dtype), None, None


def runs_gated_norm(
    hidden_states: torch.Tensor, gate: torch.Tensor | None, weight: torch.Tensor, group_size: int
) -> bool:
    """Whether :func:`grouped_gated_rmsnorm` takes these: a kernel device, fp32/bf16/fp16 throughout, whole groups."""
    tensors = (hidden_states, weight) if gate is None else (hidden_states, gate, weight)
    return (
        hidden_states.device.type in KERNEL_DEVICE_TYPES
        and all(t.dtype in _KINDS for t in tensors)
        and torch.promote_types(weight.dtype, hidden_states.dtype) in _KINDS
        and hidden_states.shape[-1] % group_size == 0
    )


def grouped_gated_rmsnorm(
    hidden_states: torch.Tensor, gate: torch.Tensor | None, weight: torch.Tensor, group_size: int, eps: float
) -> torch.Tensor:
    """Upstream's ``NemotronHRMSNormGated.forward``: ``weight * (h * rsqrt(mean_group(h^2) + eps)).to(x.dtype)`` with
    ``h = x.float() * silu(gate.float())`` (``x`` alone without a gate)."""
    return _GatedNorm.apply(hidden_states, gate, weight, group_size, eps)
