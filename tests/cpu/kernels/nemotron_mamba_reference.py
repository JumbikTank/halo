"""Checks of the Nemotron-H Mamba kernels (``halo/kernels/nemotron_mamba.py``, ``halo/kernels/scalar_gated_dqkg.py``)
against the torch they replace, each returning findings. Imported only by a process that set ``TRITON_INTERPRET=1``
before Triton was imported. The interpreter reads a bf16 ``tl.dot`` operand as raw bits, so the dq/dk/dg kernel runs
on fp16 and fp32 operands here (fla's own tests hold both); the elementwise kernels run every dtype."""

import contextlib
import logging
import math
import os
import types
from collections.abc import Iterator

import torch
import transformers.models.nemotron_h.modeling_nemotron_h as nemotron_modeling
import triton
import triton.language as tl
from fla.ops.common import chunk_o
from transformers import NemotronHConfig, NemotronHForCausalLM

from halo.kernels import nemotron_mamba, scalar_gated_dqkg
from halo.kernels.fla_launch import apply_fla_launch_options
from halo.kernels.gated_delta_backward import chunk_bwd_dqkwg_torch
from halo.kernels.nemotron_mamba import grouped_gated_rmsnorm, mamba2_discretize, mamba2_skip_add
from halo.kernels.scalar_gated_dqkg import chunk_bwd_dqkg_triton
from halo.models.families import nemotron_h
from tests.common.models import TINY_NEMOTRON_H_CONFIG

_INTERPRETED = ("cuda", "cpu")
# fla's chunk tests hold a 16-bit kernel to this ratio of the error's RMS to the reference's.
_FLA_RATIO = 5e-3
# A float with this many significand bits rounds to within half a unit of 2**-bits.
_SIGNIFICAND_BITS = {torch.float32: 24, torch.bfloat16: 8, torch.float16: 11}
_LOG2 = math.log(2)
_SCAN_CHUNK = 16


def _err_ratio(got: torch.Tensor, want: torch.Tensor) -> float:
    got, want = got.double(), want.double()
    return ((got - want).pow(2).mean().sqrt() / want.pow(2).mean().sqrt().clamp_min(1e-300)).item()


def _rel(got: torch.Tensor, want: torch.Tensor) -> float:
    got, want = got.double(), want.double()
    return ((got - want).norm() / want.norm().clamp_min(1e-300)).item()


def _within_units(name: str, got: torch.Tensor, want: torch.Tensor, dtype: torch.dtype, units: float, share: float):
    """``got`` within ``units`` units in the last place of ``dtype`` of ``want`` everywhere, and equal to it bit for bit
    on at least ``share`` of the elements: rounded where ``want`` rounds, up to the odd neighbour where an fp32
    transcendental or sum lands on the other side of a rounding boundary."""
    got, want = got.double(), want.double()
    unit = want.abs().clamp_min(torch.finfo(dtype).tiny) * 2.0 ** (1 - _SIGNIFICAND_BITS[dtype])
    findings = []
    worst = ((got - want).abs() / unit).max().item()
    if not worst <= units:
        findings.append(f"{name}: {worst:.2f} units of {dtype} off")
    equal = (got == want).double().mean().item()
    if equal < share:
        findings.append(f"{name}: {equal:.4f} of elements bit-equal, under {share}")
    return findings


def _at_most(name: str, value: float, bound: float) -> list[str]:
    return [] if value <= bound else [f"{name}: {value:.3g} over {bound:.3g}"]


def _rounded_like(name: str, got: torch.Tensor, want: torch.Tensor, precision: torch.dtype | None = None) -> list[str]:
    """``got`` as close to ``want`` as two computations of one value rounded to ``precision`` (``want``'s dtype by
    default) come: in fp32 within 1e-5 of the largest magnitude (exp, log, rsqrt and sums differ in their last
    places), in a 16-bit dtype within two units and bit-equal on 98% of the elements."""
    findings = [] if got.dtype == want.dtype else [f"{name}: {got.dtype}, reference {want.dtype}"]
    precision = precision or want.dtype
    if precision == torch.float32:
        worst = ((got.double() - want.double()).abs().max() / want.double().abs().max().clamp_min(1e-300)).item()
        return findings + _at_most(name, worst, 1e-5)
    return findings + _within_units(name, got, want, precision, 2, 0.98)


def _sum_bound(dtype: torch.dtype) -> float:
    """Relative L2 two summation orders of one reduction stay within, stored in ``dtype``."""
    return max(4 * 2.0 ** (1 - _SIGNIFICAND_BITS[dtype]), 1e-5)


# --- dq/dk/dg -----------------------------------------------------------------------------------------------------


def _chunk_spans(segments, chunk_size):
    return [
        (row, slice(first, min(first + chunk_size, end)))
        for row, start, end in segments
        for first in range(start, end, chunk_size)
    ]


def _dqkg_call(*, batch, length, heads, key_dim, value_dim, bounds, state_v_first, dtype, seed) -> dict:
    """A gated, ungrouped call at scale 1 in fla's conventions: chunk-local log2 gates falling within each chunk, one
    fp32 entering state and leaving-state gradient per chunk."""
    gen = torch.Generator().manual_seed(seed)
    rand = lambda *shape: torch.randn(*shape, generator=gen)  # noqa: E731
    segments = (
        [(row, 0, length) for row in range(batch)]
        if bounds is None
        else [(0, start, end) for start, end in zip(bounds[:-1], bounds[1:], strict=True)]
    )
    spans = _chunk_spans(segments, _SCAN_CHUNK)
    gates = torch.zeros(batch, length, heads)
    for row, span in spans:
        gates[row, span] = -(torch.rand(span.stop - span.start, heads, generator=gen) * 0.4).cumsum(0) / _LOG2
    state = (value_dim, key_dim) if state_v_first else (key_dim, value_dim)
    rows = 1 if bounds is not None else batch
    call = {
        "q": rand(batch, length, heads, key_dim).to(dtype),
        "k": (rand(batch, length, heads, key_dim) / key_dim**0.5).to(dtype),
        "v": rand(batch, length, heads, value_dim).to(dtype),
        "do": rand(batch, length, heads, value_dim).to(dtype),
        "h": rand(rows, len(spans) // rows, heads, *state),
        "dh": rand(rows, len(spans) // rows, heads, *state),
        "g": gates,
        "scale": 1.0,
        "state_v_first": state_v_first,
        "chunk_size": _SCAN_CHUNK,
    }
    if bounds is not None:
        call["cu_seqlens"] = torch.tensor(bounds, dtype=torch.int32)
    return call


_DQKG_CASES = {
    "dense_partial_chunk_k_first": {"batch": 2, "length": 37, "bounds": None, "state_v_first": False},
    "dense_partial_chunk_v_first": {"batch": 2, "length": 37, "bounds": None, "state_v_first": True},
    "packed_empty_segment_k_first": {"batch": 1, "length": 70, "bounds": (0, 5, 5, 40, 70), "state_v_first": False},
    "packed_v_first": {"batch": 1, "length": 70, "bounds": (0, 33, 70), "state_v_first": True},
}
# Two key blocks of 64 (the second one partial), and widths under one tile.
_DQKG_WIDTHS = ((80, 24), (8, 8))


def dqkg_findings() -> list[str]:
    """The Triton kernel against the torch stand-in on the same operands, and both against float64 math on them: fp32
    operands to fp32 rounding, fp16 to fla's ratio."""
    findings = []
    for name, case in _DQKG_CASES.items():
        for key_dim, value_dim in _DQKG_WIDTHS:
            for dtype in (torch.float32, torch.float16):
                label = f"{name} K={key_dim} V={value_dim} {dtype}"
                call = _dqkg_call(heads=3, key_dim=key_dim, value_dim=value_dim, dtype=dtype, seed=key_dim, **case)
                got = chunk_bwd_dqkg_triton(**call)
                torch_got = chunk_bwd_dqkwg_torch(**call)
                exact = chunk_bwd_dqkwg_torch(
                    **{
                        k: (v.double() if isinstance(v, torch.Tensor) and v.is_floating_point() else v)
                        for k, v in call.items()
                    }
                )
                if got[2] is not None:
                    findings.append(f"{label}: dw {got[2]}")
                for out, mine, stand_in, want in zip(("dq", "dk", "dw", "dg"), got, torch_got, exact, strict=True):
                    if mine is None:
                        continue
                    if mine.dtype != stand_in.dtype or mine.shape != stand_in.shape:
                        findings.append(
                            f"{label} {out}: {mine.dtype}{tuple(mine.shape)} vs {stand_in.dtype}{tuple(stand_in.shape)}"
                        )
                        continue
                    bound = 1e-5 if dtype == torch.float32 else _FLA_RATIO
                    findings += _at_most(f"{label} {out} vs float64", _err_ratio(mine, want), bound)
                    findings += _at_most(f"{label} {out} vs torch", _err_ratio(mine, stand_in), bound)
    return findings


def _set_hopper_triton_3_6() -> None:
    """fla's own flags for its #640 check, as on an H100 under the images' Triton 3.6."""
    chunk_o.IS_NVIDIA_HOPPER, chunk_o.TRITON_ABOVE_3_4_0, chunk_o.TRITON_ABOVE_3_7_1 = True, True, False


def dispatch_findings() -> list[str]:
    """fla's dispatch where it refuses its kernel: Halo's Triton kernel for the scalar-gated scale-1 call, the torch
    stand-in for a scaled call and under ``HALO_FLA_TORCH_GATED_BACKWARD=1``."""
    _set_hopper_triton_3_6()
    scalar_gated_dqkg.KERNEL_DEVICE_TYPES = _INTERPRETED
    apply_fla_launch_options()
    call = _dqkg_call(
        batch=1,
        length=70,
        heads=2,
        key_dim=32,
        value_dim=16,
        bounds=(0, 33, 70),
        state_v_first=False,
        dtype=torch.float16,
        seed=7,
    )
    findings = []
    with _capturing(logging.getLogger("fla.backends")) as records:
        routed = chunk_o.chunk_bwd_dqkwg(**call)
    direct = chunk_bwd_dqkg_triton(**call)
    for index, name in ((0, "dq"), (1, "dk"), (3, "dg")):
        if not torch.equal(routed[index], direct[index]):
            findings.append(f"dispatched {name} differs from the Triton kernel's")
    if not any("-> halo_triton" in record for record in records):
        findings.append(f"fla did not name halo_triton: {records}")
    scaled = dict(call, scale=0.5)
    for got, want in zip(chunk_o.chunk_bwd_dqkwg(**scaled), chunk_bwd_dqkwg_torch(**scaled), strict=True):
        if (got is None) != (want is None) or (got is not None and not torch.equal(got, want)):
            findings.append("a scaled call did not reach the torch stand-in")
    os.environ["HALO_FLA_TORCH_GATED_BACKWARD"] = "1"
    try:
        for got, want in zip(chunk_o.chunk_bwd_dqkwg(**call), chunk_bwd_dqkwg_torch(**call), strict=True):
            if (got is None) != (want is None) or (got is not None and not torch.equal(got, want)):
                findings.append("HALO_FLA_TORCH_GATED_BACKWARD=1 did not keep the torch stand-in")
    finally:
        del os.environ["HALO_FLA_TORCH_GATED_BACKWARD"]
    return findings


@contextlib.contextmanager
def _capturing(logger: logging.Logger) -> Iterator[list[str]]:
    """The messages ``logger`` emits at INFO inside the block."""
    records: list[str] = []
    handler = logging.Handler()
    handler.emit = lambda record: records.append(record.getMessage())
    level = logger.level
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    try:
        yield records
    finally:
        logger.removeHandler(handler)
        logger.setLevel(level)


# --- Discretization, D skip, gated norm ---------------------------------------------------------------------------

_BATCH, _LENGTH, _HEADS, _HEAD_DIM = 2, 37, 4, 12


def _strided(shape: tuple[int, ...], dtype: torch.dtype, gen: torch.Generator, scale: float = 1.0) -> torch.Tensor:
    """A ``[B, L, ...]`` slice of a wider projection, as the mixer's split hands its parts over."""
    width = math.prod(shape[2:])
    wide = torch.randn(*shape[:2], width + 5, generator=gen) * scale
    return wide[..., 3 : 3 + width].to(dtype).unflatten(-1, shape[2:])


_DISCRETIZE_CASES = {
    # The release's dtypes: bf16 projections and bias, fp32 A, a bf16 scan input; the raw step spans softplus'
    # threshold of 20 and the far negative side, where log(1 + e^u) rounds to 0 and log1p does not.
    "release_bf16": {
        "x": torch.bfloat16,
        "dt": torch.bfloat16,
        "bias": torch.bfloat16,
        "v": torch.bfloat16,
        "limit": (0.0, math.inf),
        "softplus": True,
    },
    "fp32_clamped": {
        "x": torch.float32,
        "dt": torch.float32,
        "bias": torch.float32,
        "v": torch.float16,
        "limit": (0.05, 3.0),
        "softplus": True,
    },
    "fp32_bias_on_bf16_step_no_softplus": {
        "x": torch.bfloat16,
        "dt": torch.bfloat16,
        "bias": torch.float32,
        "v": torch.bfloat16,
        "limit": (0.01, 2.0),
        "softplus": False,
    },
}


def _discretize_leaves(case: dict, seed: int) -> dict:
    gen = torch.Generator().manual_seed(seed)
    dt = _strided((_BATCH, _LENGTH, _HEADS), case["dt"], gen, scale=12.0)
    return {
        "hidden_states": _strided((_BATCH, _LENGTH, _HEADS, _HEAD_DIM), case["x"], gen),
        "dt": dt,
        "A": -torch.exp(torch.randn(_HEADS, generator=gen)),
        "dt_bias": torch.randn(_HEADS, generator=gen).to(case["bias"]),
    }


def _grads(function, leaves: dict, upstream: list[torch.Tensor]) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    inputs = {name: tensor.detach().clone().requires_grad_() for name, tensor in leaves.items()}
    outputs = function(**inputs)
    outputs = outputs if isinstance(outputs, tuple) else (outputs,)
    grads = torch.autograd.grad(
        outputs, list(inputs.values()), [u.to(o.dtype) for u, o in zip(upstream, outputs, strict=True)]
    )
    return [o.detach() for o in outputs], list(grads)


def discretize_findings() -> list[str]:
    """``(v, g)`` and every input's gradient against :func:`~halo.models.families.nemotron_h._eager_scan_inputs`, the
    torch region the kernel replaces, rounded at the same points."""
    findings = []
    for seed, (name, case) in enumerate(_DISCRETIZE_CASES.items()):
        nemotron_h._FUSED_SCAN_DTYPE = case["v"]
        leaves = _discretize_leaves(case, seed)
        gen = torch.Generator().manual_seed(100 + seed)
        upstream = [
            torch.randn(_BATCH, _LENGTH, _HEADS, _HEAD_DIM, generator=gen),
            torch.randn(_BATCH, _LENGTH, _HEADS, generator=gen),
        ]
        options = {"dt_softplus": case["softplus"], "dt_limit": case["limit"]}
        (v, g), mine = _grads(lambda **kw: mamba2_discretize(**kw, **options, v_dtype=case["v"]), leaves, upstream)
        (v_ref, g_ref), eager = _grads(lambda **kw: nemotron_h._eager_scan_inputs(**kw, **options), leaves, upstream)
        findings += _rounded_like(f"{name} v", v, v_ref)
        # g is fp32, A times the step, which carries dt's precision.
        findings += _rounded_like(f"{name} g", g, g_ref, case["dt"])
        for label, got, want in zip(("dx", "ddt"), mine[:2], eager[:2], strict=True):
            findings += _rounded_like(f"{name} {label}", got, want)
        for label, got, want in zip(("dA", "ddt_bias"), mine[2:], eager[2:], strict=True):
            if got.dtype != want.dtype:
                findings.append(f"{name} {label}: {got.dtype}, eager {want.dtype}")
            findings += _at_most(f"{name} {label}", _rel(got, want), _sum_bound(want.dtype))
    return findings


_SKIP_CASES = {
    "release_bf16": (torch.bfloat16, torch.bfloat16, torch.bfloat16),
    "fp16_scan_fp32_input": (torch.float16, torch.float32, torch.float32),
}


def skip_findings() -> list[str]:
    """``o.float() + D x.float()`` bit for bit, ``o``'s and ``x``'s gradients bit for bit (each one rounding of one
    product), ``D``'s to fp32 summation order."""
    findings = []
    for seed, (name, (o_dtype, x_dtype, d_dtype)) in enumerate(_SKIP_CASES.items()):
        gen = torch.Generator().manual_seed(seed)
        leaves = {
            "output": torch.randn(_BATCH, _LENGTH, _HEADS, _HEAD_DIM, generator=gen).to(o_dtype),
            "hidden_states": _strided((_BATCH, _LENGTH, _HEADS, _HEAD_DIM), x_dtype, gen),
            "D": torch.linspace(0.3, 1.7, _HEADS).to(d_dtype),
        }
        upstream = [torch.randn(_BATCH, _LENGTH, _HEADS, _HEAD_DIM, generator=gen)]
        (out,), mine = _grads(mamba2_skip_add, leaves, upstream)
        (ref,), eager = _grads(
            lambda output, hidden_states, D: output.float() + D[..., None] * hidden_states.float(), leaves, upstream
        )
        if out.dtype != ref.dtype or not torch.equal(out, ref):
            findings.append(f"{name}: output differs from eager ({out.dtype}, {ref.dtype})")
        for label, got, want in zip(("do", "dx"), mine[:2], eager[:2], strict=True):
            if got.dtype != want.dtype or not torch.equal(got, want):
                findings.append(f"{name} {label}: differs from eager's")
        findings += _at_most(f"{name} dD", _rel(mine[2], eager[2]), _sum_bound(d_dtype))
    return findings


_NORM_CASES = {
    # The mixer's: the scan's fp32 output, the bf16 gate and weight, groups of a power of two.
    "release_fp32_input": {
        "x": torch.float32,
        "gate": torch.bfloat16,
        "weight": torch.bfloat16,
        "features": 64,
        "group": 16,
    },
    "bf16_throughout": {
        "x": torch.bfloat16,
        "gate": torch.bfloat16,
        "weight": torch.bfloat16,
        "features": 64,
        "group": 32,
    },
    "ungated_odd_group": {"x": torch.float32, "gate": None, "weight": torch.float32, "features": 72, "group": 24},
}


def norm_findings() -> list[str]:
    """Upstream's ``NemotronHRMSNormGated.forward`` on the same module: the output, the input's, the gate's and the
    weight's gradients."""
    findings = []
    for seed, (name, case) in enumerate(_NORM_CASES.items()):
        gen = torch.Generator().manual_seed(seed)
        leaves = {
            "hidden_states": torch.randn(_BATCH, _LENGTH, case["features"], generator=gen).to(case["x"]) * 3,
            "weight": (1 + 0.3 * torch.randn(case["features"], generator=gen)).to(case["weight"]),
        }
        if case["gate"] is not None:
            leaves["gate"] = _strided((_BATCH, _LENGTH, case["features"]), case["gate"], gen, scale=2.0)
        upstream = [torch.randn(_BATCH, _LENGTH, case["features"], generator=gen)]

        def upstream_norm(hidden_states, weight, gate=None):
            module = types.SimpleNamespace(weight=weight, group_size=case["group"], variance_epsilon=1e-5)
            return nemotron_h.UPSTREAM_GATED_NORM_FORWARD(module, hidden_states, gate)

        def kernel_norm(hidden_states, weight, gate=None):
            return grouped_gated_rmsnorm(hidden_states, gate, weight, case["group"], 1e-5)

        (out,), mine = _grads(kernel_norm, leaves, upstream)
        (ref,), eager = _grads(upstream_norm, leaves, upstream)
        findings += _rounded_like(f"{name} output", out, ref)
        for label, got, want in zip(("dx", "dweight", "dgate"), mine, eager, strict=False):
            if got.dtype != want.dtype:
                findings.append(f"{name} {label}: {got.dtype}, upstream {want.dtype}")
            findings += _at_most(f"{name} {label}", _rel(got, want), _sum_bound(want.dtype))
    return findings


# --- The whole Mamba block ----------------------------------------------------------------------------------------


def _chunk_form(q, k, v, gates, segments):
    """fla's chunk form at scale 1 in fp32 on chunk-local gates: the output, and each chunk's entering and leaving
    state ``[H, K, V]``, chunks in fla's state order."""
    out = torch.zeros(v.shape, dtype=torch.float32)
    entering, leaving = [], []
    for row, span in _chunk_spans(segments, _SCAN_CHUNK):
        if span.start in {start for seg_row, start, _ in segments if seg_row == row}:
            state = torch.zeros(q.shape[2], q.shape[3], v.shape[3])
        q_c, k_c, v_c = (x[row, span].transpose(0, 1) for x in (q, k, v))
        g_c = gates[row, span].T
        decay = torch.exp(g_c[:, :, None] - g_c[:, None, :]).tril()
        inner = ((q_c @ k_c.transpose(-1, -2)) * decay) @ v_c
        out[row, span] = ((q_c * g_c.exp()[..., None]) @ state + inner).transpose(0, 1)
        following = g_c[:, -1].exp()[:, None, None] * state
        following = following + (k_c * (g_c[:, -1:] - g_c).exp()[..., None]).transpose(-1, -2) @ v_c
        entering.append(state)
        leaving.append(following)
        state = following
    return out, entering, leaving


class _FlaContractScan(torch.autograd.Function):
    """FLA's ``chunk_simple_gla`` at scale 1 in torch: the chunk form forward; in the backward ``dv`` from autograd of
    its recompute, and ``dq``, ``dk`` and the gates' gradient from fla's ``chunk_bwd_dqkwg`` dispatch on fla's
    arguments (log2 chunk-local gates, fp32 states), then reverse-cumulated per chunk as fla does."""

    @staticmethod
    def forward(ctx, q, k, v, g, segments, cu_seqlens):
        gates = torch.zeros(g.shape, dtype=torch.float32)
        for row, span in _chunk_spans(segments, _SCAN_CHUNK):
            gates[row, span] = g[row, span].float().cumsum(0)
        ctx.save_for_backward(q, k, v, gates)
        ctx.segments, ctx.cu_seqlens = segments, cu_seqlens
        return _chunk_form(q.float(), k.float(), v.float(), gates, segments)[0].to(q.dtype)

    @staticmethod
    def backward(ctx, do):
        q, k, v, gates = ctx.saved_tensors
        with torch.enable_grad():
            v32 = v.float().requires_grad_()
            out, entering, leaving = _chunk_form(q.float(), k.float(), v32, gates, ctx.segments)
            *state_grads, dv = torch.autograd.grad((out * do.float()).sum(), [*leaving, v32], allow_unused=True)
        rows = 1 if ctx.cu_seqlens is not None else q.shape[0]
        states = torch.stack([s.detach() for s in entering]).view(rows, -1, *entering[0].shape)
        dh = torch.stack([torch.zeros_like(s) if d is None else d for s, d in zip(entering, state_grads, strict=True)])
        dq, dk, _, dgates = chunk_o.chunk_bwd_dqkwg(
            q=q,
            k=k,
            v=v,
            do=do.contiguous(),
            h=states,
            dh=dh.view(states.shape),
            g=gates / _LOG2,
            scale=1.0,
            cu_seqlens=ctx.cu_seqlens,
            chunk_size=_SCAN_CHUNK,
        )
        dg = torch.zeros_like(dgates)
        for row, span in _chunk_spans(ctx.segments, _SCAN_CHUNK):
            dg[row, span] = dgates[row, span].flip(0).cumsum(0).flip(0)
        return dq, dk, dv.to(v.dtype), dg, None, None


def fla_contract_scan(q, k, v, g, scale, cu_seqlens=None, cu_seqlens_cpu=None):
    """``chunk_simple_gla``'s call and return as the fused route makes it."""
    assert scale == 1.0
    edges = [0, q.shape[1]] if cu_seqlens_cpu is None else cu_seqlens_cpu.tolist()
    segments = [
        (row, start, end) for row in range(q.shape[0]) for start, end in zip(edges[:-1], edges[1:], strict=True)
    ]
    return _FlaContractScan.apply(q, k, v, g, segments, cu_seqlens), None


def _mamba_block(dtype: torch.dtype) -> nemotron_modeling.NemotronHBlock:
    torch.manual_seed(5)
    model = NemotronHForCausalLM(NemotronHConfig(**TINY_NEMOTRON_H_CONFIG)).to(dtype).train()
    block = next(
        module
        for module in model.modules()
        if isinstance(module, nemotron_modeling.NemotronHBlock)
        and isinstance(module.mixer, nemotron_modeling.NemotronHMamba2Mixer)
    )
    with torch.no_grad():
        block.mixer.in_proj.weight.mul_(8.0)
    return block


def _block_run(block, rows: tuple[tuple[int, ...], ...], route: str) -> dict[str, torch.Tensor]:
    """The block's output and every gradient on packed ``rows``: ``reference`` the CPU's per-document fp32 body,
    ``eager`` the fused route with the torch regions and stand-in, ``kernels`` with every Triton kernel."""
    kernels = _INTERPRETED if route == "kernels" else ("cuda",)
    nemotron_mamba.KERNEL_DEVICE_TYPES = scalar_gated_dqkg.KERNEL_DEVICE_TYPES = kernels
    nemotron_h._FUSED_SCAN_DEVICE_TYPES = ("cuda",) if route == "reference" else _INTERPRETED
    width = max(sum(row) for row in rows)
    seq_idx = torch.stack(
        [
            torch.cat([torch.full((n,), i) for i, n in enumerate(row)] + [torch.full((width - sum(row),), len(row))])
            for row in rows
        ]
    ).int()
    gen = torch.Generator().manual_seed(11)
    hidden = torch.randn(len(rows), width, block.norm.weight.shape[0], generator=gen).to(block.norm.weight.dtype)
    hidden.requires_grad_()
    block.zero_grad(set_to_none=True)
    out = block(hidden, seq_idx=seq_idx)
    out.backward(torch.randn(out.shape, generator=gen).to(out.dtype))
    result = {"output": out.detach(), "input": hidden.grad}
    result |= {name: p.grad for name, p in block.named_parameters() if p.grad is not None}
    return result


def _counted(owner, name: str, counts: dict, wrap=lambda function: function) -> None:
    """``owner.name`` counting its calls into ``counts[name]``; ``wrap`` rebinds it as it was (a staticmethod)."""
    original = getattr(owner, name)

    def counting(*args, **kwargs):
        counts[name] = counts.get(name, 0) + 1
        return original(*args, **kwargs)

    setattr(owner, name, wrap(counting))


# The kernels against the torch regions on the same scan: fp32 rounding (fp32), a few bf16 units (bf16).
_BLOCK_CLOSE = {torch.float32: 1e-4, torch.bfloat16: 2e-2}


def block_findings() -> list[str]:
    """A tiny Nemotron-H Mamba block, forward and backward, on packed and on plain rows: with every kernel (discretize,
    skip, gated norm, dq/dk/dg through fla's dispatch) against the same route on the torch regions and stand-in, and
    both against the per-document body, each kernel run once per pass. The scan between them is FLA's contract in torch
    (FLA's own kernels do not run under the interpreter) on fp16 operands (its bf16 ``tl.dot`` reads raw bits)."""
    nemotron_h.apply_nemotron_h_patches()
    _set_hopper_triton_3_6()
    apply_fla_launch_options()
    nemotron_h.chunk_simple_gla = fla_contract_scan
    nemotron_h._FUSED_SCAN_DTYPE = torch.float16
    counts: dict[str, int] = {}
    for name in ("mamba2_discretize", "mamba2_skip_add", "grouped_gated_rmsnorm"):
        _counted(nemotron_h, name, counts)
    _counted(scalar_gated_dqkg.TritonScalarGatedBackend, "chunk_bwd_dqkwg", counts, staticmethod)
    findings = []
    for dtype in (torch.float32, torch.bfloat16):
        block = _mamba_block(dtype)
        for rows in (((20, 7, 13),), ((40,), (40,))):
            label = f"{dtype} rows {rows}"
            reference = _block_run(block, rows, "reference")
            eager = _block_run(block, rows, "eager")
            counts.clear()
            kernels = _block_run(block, rows, "kernels")
            if counts != {
                name: 1
                for name in ("mamba2_discretize", "mamba2_skip_add", "grouped_gated_rmsnorm", "chunk_bwd_dqkwg")
            }:
                findings.append(f"{label}: kernel calls {counts}")
            if reference.keys() != kernels.keys() or eager.keys() != kernels.keys():
                findings.append(f"{label}: gradients {sorted(kernels)} vs {sorted(reference)}")
                continue
            for name, value in kernels.items():
                if not torch.isfinite(value).all():
                    findings.append(f"{label} {name}: non-finite")
                gap = _rel(value, eager[name])
                findings += _at_most(f"{label} {name} kernels vs torch regions", gap, _BLOCK_CLOSE[dtype])
                # The scan's fp16 operands dominate the distance to the per-document body; the kernels add none.
                floor = _rel(eager[name], reference[name])
                findings += _at_most(
                    f"{label} {name} kernels vs per-document body",
                    _rel(value, reference[name]),
                    1.5 * floor + _BLOCK_CLOSE[dtype],
                )
    return findings


@triton.jit
def _rounding_kernel(x, out, n, KIND: tl.constexpr, BLOCK: tl.constexpr):
    offsets = tl.arange(0, BLOCK)
    mask = offsets < n
    tl.store(out + offsets, nemotron_mamba._round(tl.load(x + offsets, mask=mask), KIND), mask=mask)


def rounding_findings() -> list[str]:
    """The kernels' in-register rounding against torch's casts, bit for bit, on fp32 values of every exponent, ties,
    halfway-plus-one values, infinities and NaN."""
    bits = torch.randint(-(2**31), 2**31 - 1, (4000,), dtype=torch.int64, generator=torch.Generator().manual_seed(3))
    values = bits.to(torch.int32).view(torch.float32)
    ties = torch.tensor([1 + 2**-8, 1 + 3 * 2**-8, 1 + 2**-8 + 2**-20, -(1 + 2**-8), 3.0e38, 65520.0, 65519.0])
    values = torch.cat([values, ties, torch.tensor([math.inf, -math.inf, math.nan, 0.0, -0.0])])
    findings = []
    for kind, dtype in ((1, torch.bfloat16), (2, torch.float16)):
        out = torch.empty_like(values)
        _rounding_kernel[(1,)](values, out, values.numel(), KIND=kind, BLOCK=triton.next_power_of_2(values.numel()))
        want = values.to(dtype).float()
        same = (out.view(torch.int32) == want.view(torch.int32)) | (out.isnan() & want.isnan())
        if not same.all():
            index = (~same).nonzero()[0].item()
            findings.append(
                f"{dtype}: {values[index].item()!r} -> {out[index].item()!r}, torch {want[index].item()!r}"
            )
    return findings
