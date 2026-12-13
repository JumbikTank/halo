#!/usr/bin/env python
"""AdamWBF16's fused fp32 step: which params take it, and its kernel against the eager fp32 step as torch 2.11's CUDA
kernels round it, interpreted (in a fresh process, since ``TRITON_INTERPRET`` is read at kernel definition) and
compiled to PTX."""

import collections
import math
import re
import types
from fractions import Fraction

import numpy as np
import pytest
import torch
import torch.nn as nn
import triton
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource
from triton.runtime import interpreter

from halo.optimizers import adamw_bf16
from halo.optimizers.adamw_bf16 import (
    _BLOCKS_PER_PROGRAM,
    _MAX_TENSORS_PER_LAUNCH,
    AdamWBF16,
    _adam_fp32_kernel,
    _divisibility,
    _fused_update,
    _launch_fused,
    _launch_tables,
    _tensors_per_launch,
    adamw_bf16_optimizer_from_args,
)
from halo.optimizers.stochastic_rounding import SR_BLOCK_SIZE
from tests.common.repo import probe_findings

_F32 = np.float32
# (shape, group): group 0 decays; group 1 does not, on its own lr, betas and eps; group 2 runs at lr 0, where the
# update's sign of zero decides a -0.0 weight.
_SHAPES = (
    ((1,), 0),
    ((15,), 1),
    ((16,), 0),
    ((1023,), 2),
    ((33, 65), 0),
    ((4097,), 1),
    (((2 * _BLOCKS_PER_PROGRAM + 3) * SR_BLOCK_SIZE + 5,), 0),
    ((2048,), 1),
    ((0,), 0),
    ((48,), 2),
)
_GROUPS = (
    {"weight_decay": 0.1},
    {"weight_decay": 0.0, "lr": 3e-3, "betas": (0.8, 0.99), "eps": 1e-6},
    {"weight_decay": 0.0, "lr": 0.0, "betas": (0.9, 0.95)},
)
# Its grad is absent on odd steps.
_INTERMITTENT = 5
# Step: (grad scale, skip flag), None where the step takes none. Step 3's grads hold a NaN and an inf.
_STEPS = {1: (None, None), 2: (0.3, None), 3: (0.3, True), 4: (None, False), 5: (0.7, False), 6: (None, None)}
_SKIPPED_STEP = 3
# Other roundings than the eager step's, each of which the comparison must tell apart: the interpreter's own FMA, which
# rounds the product first; the bf16 kernel's second moment, fma((1 - beta2) * g, g, .); a true division by bc2_sqrt;
# the weight update rounded before it is added; the first moment rounded before it is added.
_OTHER_FORMS = ("rounded_fma", "square_fused_first", "divides_by_bc2", "rounded_weight_update", "rounded_first_moment")
_MARKER = "FUSED_FP32_ADAMW_MISMATCHES:"
_PROBE = f"""
import os
os.environ["TRITON_INTERPRET"] = "1"
from tests.cpu.optimizers.test_adamw_fp32_fused import interpreted_step_mismatches
print({_MARKER!r} + "|".join(interpreted_step_mismatches()))
"""
_TARGETS = tuple(GPUTarget("cuda", arch, 32) for arch in (100, 103))
_F32_OP = re.compile(
    r"^\s*(?:@!?%p\d+\s+)?((?:fma|mul|add|sub|div|sqrt|rcp|rsqrt|neg|abs|max|min|mad|cvt)\.[\w.]*f32\w*)\s", re.M
)
# IEEE round-to-nearest and no flush to zero, as torch's CUDA kernels compute; .rn also keeps ptxas from contracting a
# mul and an add.
_EXACT_OPS = frozenset(
    {
        "fma.rn.f32",
        "fma.rn.f32x2",
        "mul.rn.f32",
        "mul.rn.f32x2",
        "add.rn.f32",
        "add.rn.f32x2",
        "sqrt.rn.f32",
        "div.rn.f32",
    }
)


class _CudaParameter(nn.Parameter):
    @property
    def is_cuda(self) -> bool:
        return True


def fma_rn(x, y, z) -> np.ndarray:
    """fp32 ``fma(x, y, z)`` rounded once, as ``fma.rn.f32``. The float64 product is exact, and its sum with ``z``
    rounded to odd rounds to the nearest fp32 as the exact sum does."""
    product = np.asarray(x, np.float64) * np.asarray(y, np.float64)
    addend = np.asarray(z, np.float64)
    with np.errstate(invalid="ignore", over="ignore"):
        total = product + addend
        # TwoSum: total + error is the exact sum.
        addend_part = total - product
        error = (product - (total - addend_part)) + (addend - addend_part)
        to_odd = np.isfinite(total) & (error != 0) & ((total.view(np.int64) & 1) == 0)
        return np.where(to_odd, np.nextafter(total, np.copysign(np.inf, error)), total).astype(np.float32)


def _rounded_fma(x, y, z) -> np.ndarray:
    return (np.asarray(x, np.float32) * np.asarray(y, np.float32) + np.asarray(z, np.float32)).astype(np.float32)


def eager_cuda_step(state: dict, grad: np.ndarray, group: dict, step: int, scale: float | None, form: str) -> dict:
    """``AdamWBF16``'s eager fp32 step on numpy mirrors, each op rounded as its torch 2.11 CUDA kernel rounds it
    (``_adam_fp32_kernel`` names the kernels), or in one of :data:`_OTHER_FORMS`."""
    beta1, beta2 = group["betas"]
    lr, eps, wd = group["lr"], group["eps"], group["weight_decay"]
    fma = _rounded_fma if form == "rounded_fma" else fma_rn
    g = grad if scale is None else grad * _F32(scale)
    one_minus_beta1, one_minus_beta2 = _F32(1.0 - beta1), _F32(1.0 - beta2)
    if form == "rounded_first_moment":
        ea = one_minus_beta1 * g + state["exp_avg"] * _F32(beta1)
    else:
        ea = fma(one_minus_beta1, g, state["exp_avg"] * _F32(beta1))
    if form == "square_fused_first":
        easq = fma(one_minus_beta2 * g, g, state["exp_avg_sq"] * _F32(beta2))
    else:
        easq = fma(one_minus_beta2, g * g, state["exp_avg_sq"] * _F32(beta2))
    p = state["p"] * _F32(1.0 - lr * wd) if wd != 0.0 else state["p"]
    bc2_sqrt = math.sqrt(1.0 - beta2**step)
    corrected = np.sqrt(easq) / _F32(bc2_sqrt) if form == "divides_by_bc2" else np.sqrt(easq) * _F32(1.0 / bc2_sqrt)
    denom = corrected + _F32(eps)
    neg_step_size = _F32(-lr / (1.0 - beta1**step))
    if form == "rounded_weight_update":
        return {"p": p + neg_step_size * (ea / denom), "exp_avg": ea, "exp_avg_sq": easq}
    return {"p": fma(neg_step_size, ea / denom, p), "exp_avg": ea, "exp_avg_sq": easq}


def _same_bits(a: np.ndarray, b: np.ndarray) -> bool:
    return a.shape == b.shape and np.array_equal(a.view(np.int32), b.view(np.int32))


def _params_and_grad_views() -> tuple[list[nn.Parameter], list[list[torch.Tensor]]]:
    """Odd params view one buffer at odd element offsets; every step's grads view another, in reverse order and off the
    16-byte boundary for odd params. A tenth of the weights are -0.0 and a slice of each grad is ~1e-20, whose square
    is subnormal."""
    generator = torch.Generator().manual_seed(0)
    sizes = [math.prod(shape) for shape, _ in _SHAPES]
    room = sum(sizes) + 4 * (len(sizes) + 1)
    shared = torch.randn(room, generator=generator) * 0.02
    params, cursor = [], 0
    for i, ((shape, _), n) in enumerate(zip(_SHAPES, sizes, strict=True)):
        if i % 2:
            cursor = -(-cursor // 4) * 4 + 1
            data = shared.narrow(0, cursor, n).view(shape)
            cursor += n
        else:
            data = torch.randn(shape, generator=generator) * 0.02
        data.view(-1)[::10] = -0.0
        params.append(_CudaParameter(data))
    grads = []
    for step in _STEPS:
        buffer = torch.randn(room, generator=generator)
        views: dict[int, torch.Tensor] = {}
        cursor = 0
        for i in reversed(range(len(sizes))):
            cursor = -(-cursor // 4) * 4 + (i % 2)
            view = buffer.narrow(0, cursor, sizes[i])
            view[: sizes[i] // 8] *= 1e-20
            if step == _SKIPPED_STEP and i in (0, 4):
                view[-1] = float("nan") if i == 0 else float("inf")
            views[i] = view.view(_SHAPES[i][0])
            cursor += sizes[i]
        grads.append([views[i] for i in range(len(sizes))])
    return params, grads


def _create_fma(self, x, y, z):
    return interpreter.TensorHandle(fma_rn(x.data, y.data, z.data), z.dtype.scalar)


def interpreted_step_mismatches() -> list[str]:
    """Step :data:`_SHAPES` through ``AdamWBF16`` in sm_103's fused launches, the interpreter's FMA rounding once as the
    GPU's does, beside :func:`eager_cuda_step`; name every differing tensor and every one of :data:`_OTHER_FORMS` the
    run never tells apart."""
    launched: list[nn.Parameter] = []
    launch = adamw_bf16._launch_fused

    def counted_launch(updates, *args):
        launched.extend(update.param for update in updates)
        return launch(updates, *args)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(interpreter.InterpreterBuilder, "create_fma", _create_fma)
        patch.setattr(torch.Tensor, "pin_memory", lambda self: self)
        patch.setattr(adamw_bf16, "_tensors_per_launch", lambda device: _MAX_TENSORS_PER_LAUNCH)
        patch.setattr(adamw_bf16, "_launch_fused", counted_launch)
        return _step_mismatches(launched)


def _step_mismatches(launched: list[nn.Parameter]) -> list[str]:
    params, grads = _params_and_grad_views()
    groups = [
        {
            "params": [p for p, (_, g) in zip(params, _SHAPES, strict=True) if g == group],
            "param_names": [f"p{i}" for i, (_, g) in enumerate(_SHAPES) if g == group],
            **options,
        }
        for group, options in enumerate(_GROUPS)
    ]
    optimizer = AdamWBF16(groups, lr=1e-2)
    group_of = {id(p): group for group in optimizer.param_groups for p in group["params"]}
    mirrors = [
        {"p": p.detach().numpy().copy(), "exp_avg": np.zeros(p.shape, _F32), "exp_avg_sq": np.zeros(p.shape, _F32)}
        for p in params
    ]
    steps = [0] * len(params)
    found, told_apart = [], set()
    for (step, (scale, skip)), step_grads in zip(_STEPS.items(), grads, strict=True):
        skipped = bool(skip)
        for i, (p, grad) in enumerate(zip(params, step_grads, strict=True)):
            p.grad = None if i == _INTERMITTENT and step % 2 else grad
        if scale is not None:
            optimizer.defer_grad_scale(torch.tensor(scale))
        if skip is not None:
            optimizer.skip_next_step_if(torch.tensor(skip))
        launched.clear()
        optimizer.step()
        if skip is not None:
            optimizer.settle_step(skipped=skipped)
        for i, p in enumerate(params):
            if p.grad is not None and p.numel() and not any(p is q for q in launched):
                found.append(f"step {step}: p{i} took the eager step")
            if skipped:
                continue
            steps[i] += 1
            if p.grad is None:
                continue
            before = mirrors[i]
            args = (p.grad.numpy(), group_of[id(p)], steps[i], scale)
            mirrors[i] = eager_cuda_step(before, *args, form="cuda")
            for form in _OTHER_FORMS:
                other = eager_cuda_step(before, *args, form=form)
                if not all(_same_bits(other[key], mirrors[i][key]) for key in other):
                    told_apart.add(form)
        for i, p in enumerate(params):
            state = optimizer.state[p]
            if state["step"] != steps[i]:
                found.append(f"step {step}: p{i} at optimizer step {state['step']}, expected {steps[i]}")
            got = {
                "p": p.detach().numpy(),
                "exp_avg": state["exp_avg"].numpy(),
                "exp_avg_sq": state["exp_avg_sq"].numpy(),
            }
            found += [
                f"step {step}: p{i} {key} ({p.numel()} elements)"
                for key in got
                if not _same_bits(got[key], mirrors[i][key])
            ]
    found += [f"the comparison is blind to {form}" for form in _OTHER_FORMS if form not in told_apart]
    unmoved = [i for i, p in enumerate(params) if p.numel() and not mirrors[i]["exp_avg"].any()]
    if unmoved:
        found.append(f"premise: params {unmoved} never stepped")
    return found


@pytest.fixture
def capability(monkeypatch):
    _tensors_per_launch.cache_clear()
    yield lambda major_minor: monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: major_minor)
    _tensors_per_launch.cache_clear()


def _nearest_fp32(value) -> np.float32:
    """An exact rational rounded to the nearest fp32, ties to even: ``float`` alone would round twice."""
    near = np.float32(float(value))
    candidates = (np.nextafter(near, np.float32(-np.inf)), near, np.nextafter(near, np.float32(np.inf)))
    return min(candidates, key=lambda c: (abs(type(value)(float(c)) - value), int(c.view(np.int32)) & 1))


def test_fma_rn_rounds_once():
    """Against exact rationals: products of 24-bit significands added to an addend that cancels most of them, where the
    product's own rounding decides the result, and to signed zeros, subnormals and near-overflow addends."""
    generator = np.random.default_rng(0)
    x = generator.standard_normal(4000).astype(np.float32)
    y = generator.standard_normal(4000).astype(np.float32)
    z = (-(x.astype(np.float64) * y) * (1 + generator.standard_normal(4000) * 1e-6)).astype(np.float32)
    z[:8] = [0.0, -0.0, 1e-45, -1e-45, 3e38, -3e38, 1.0, -1.0]
    exact = [Fraction(float(a)) * Fraction(float(b)) + Fraction(float(c)) for a, b, c in zip(x, y, z, strict=True)]
    expected = np.array([_nearest_fp32(value) for value in exact], np.float32)
    assert _same_bits(fma_rn(x, y, z), expected)
    assert not _same_bits(_rounded_fma(x, y, z), expected), "the inputs never tell one rounding from two"
    assert _same_bits(fma_rn(_F32(-0.0), _F32(2.0), _F32(-0.0)).reshape(1), np.array([-0.0], np.float32))


@pytest.mark.parametrize("major_minor", [(10, 3), (9, 0)], ids=["sm103", "sm90"])
def test_fp32_params_launch_apart_from_bf16_where_many_tensors_launch_at_once(monkeypatch, capability, major_minor):
    """Elsewhere, and in a group whose 1 - beta2 rounds to 1 in fp32, fp32 params step eagerly."""
    capability(major_minor)
    launches = []
    monkeypatch.setattr(
        adamw_bf16, "_launch_fused", lambda updates, *_: launches.append([id(update.param) for update in updates])
    )
    monkeypatch.setattr(torch.Tensor, "pin_memory", lambda self: self)
    fp32 = [_CudaParameter(torch.zeros(32)) for _ in range(300)]
    bf16 = [_CudaParameter(torch.zeros(32, dtype=torch.bfloat16)) for _ in range(5)]
    tiny_beta2 = _CudaParameter(torch.zeros(32))
    optimizer = AdamWBF16(
        [
            {"params": [*fp32, *bf16], "param_names": [f"w{i}" for i in range(305)]},
            {"params": [tiny_beta2], "param_names": ["t"], "betas": (0.9, 2.0**-26)},
        ],
        lr=1e-2,
    )
    for p in (*fp32, *bf16, tiny_beta2):
        p.grad = torch.ones_like(p)

    optimizer.step()

    bf16_ids = [id(p) for p in bf16]
    if major_minor == (10, 3):
        fp32_ids = [id(p) for p in fp32]
        expected = [fp32_ids[:_MAX_TENSORS_PER_LAUNCH], fp32_ids[_MAX_TENSORS_PER_LAUNCH:], bf16_ids]
        stepped_eagerly = [tiny_beta2]
    else:
        expected = [[i] for i in bf16_ids]
        stepped_eagerly = [*fp32, tiny_beta2]
    assert launches == expected
    assert all(bool((p.detach() != 0).all()) for p in stepped_eagerly)


@pytest.mark.parametrize(
    ("parameter", "major_minor", "named_step"),
    [
        (
            _CudaParameter,
            (10, 3),
            f"fp32 params (standard, fused Triton step, up to {_MAX_TENSORS_PER_LAUNCH} per launch)",
        ),
        (_CudaParameter, (9, 0), "fp32 params (standard, eager step)"),
        (nn.Parameter, (10, 3), "fp32 params (standard, eager step)"),
    ],
    ids=["sm103", "sm90", "off_cuda"],
)
def test_the_build_line_names_the_step_the_fp32_params_take(capability, caplog, parameter, major_minor, named_step):
    capability(major_minor)
    model = nn.Module()
    model.weight = parameter(torch.zeros(4, 4))
    args = types.SimpleNamespace(
        weight_decay=0.0, learning_rate=1e-3, adam_beta1=0.9, adam_beta2=0.95, adam_epsilon=1e-8
    )
    with caplog.at_level("INFO", logger=adamw_bf16.logger.name):
        adamw_bf16_optimizer_from_args(model, args, ["weight"])
    (line,) = [record.getMessage() for record in caplog.records if "AdamWBF16 optimizer" in record.getMessage()]
    assert named_step in line, line


def test_fp32_update_carries_the_kernels_operands():
    """The fp32 kernel multiplies by the reciprocal CUDA's division by a Python float takes in double, and takes the
    step size negated on the host, as -0.0 at lr 0."""
    group = {"lr": 0.0, "betas": (0.9, 0.999), "eps": 1e-8, "weight_decay": 0.1}
    p = nn.Parameter(torch.zeros(4))
    p.grad = torch.zeros(4)
    state = {"step": 3, "exp_avg": torch.zeros(4), "exp_avg_sq": torch.zeros(4)}
    _, _, neg_step_size, inv_bc2_sqrt, *_ = _fused_update(p, "w", state, group).hparams
    assert math.copysign(1.0, neg_step_size) == -1.0 and neg_step_size == 0.0
    assert inv_bc2_sqrt == 1.0 / math.sqrt(1.0 - 0.999**3)


def _launch_kwargs(monkeypatch, divisible: bool, has_scale: bool, has_skip: bool) -> dict:
    """What ``_launch_fused`` hands the fp32 kernel for one tensor, aligned throughout or at an odd offset."""
    recorded = {}

    class _Launcher:
        def __getitem__(self, grid):
            return lambda *args, **kwargs: recorded.update(kwargs)

    monkeypatch.setattr(adamw_bf16, "_adam_fp32_kernel", _Launcher())
    buffer = torch.zeros(64)
    tensors = (
        (buffer, torch.zeros(64), torch.zeros(64), torch.zeros(64)) if divisible else (buffer.narrow(0, 1, 63),) * 4
    )
    update = adamw_bf16._FusedUpdate(tensors[0], tensors, (0.5,) * 8, 0, _divisibility(tensors))
    assert all(update.divisible) == divisible
    index, hparams, num_programs = _launch_tables([update])
    _launch_fused(
        [update],
        index,
        hparams,
        num_programs,
        torch.tensor(0.5) if has_scale else None,
        torch.tensor(False) if has_skip else None,
        _MAX_TENSORS_PER_LAUNCH,
    )
    return recorded


_COMPILED_CELLS = [(divisible, divisible, divisible, target) for divisible in (True, False) for target in _TARGETS]


@pytest.mark.parametrize(
    ("divisible", "has_scale", "has_skip", "target"),
    _COMPILED_CELLS,
    ids=[f"{'aligned' if d else 'odd'}-{'scale-skip' if s else 'plain'}-sm{t.arch}" for d, s, _, t in _COMPILED_CELLS],
)
def test_compiled_kernel_rounds_each_op_once_as_torch_does(monkeypatch, divisible, has_scale, has_skip, target):
    """Per element: 3 FMAs, a square root and a quotient, all IEEE round-to-nearest without flush to zero, and the
    multiplies and the ``eps`` add left uncontracted, compiled as ``_launch_fused`` launches it."""
    kwargs = _launch_kwargs(monkeypatch, divisible, has_scale, has_skip)
    options = {name: kwargs.pop(name) for name in ("num_warps", "enable_fp_fusion")}
    assert options["enable_fp_fusion"] is False
    names = _adam_fp32_kernel.arg_names
    roles = ("p_base", "grad_base", "ea_base", "easq_base")
    marked = [*(roles if divisible else ()), "index_table", "hparam_table", "grad_scale_ptr"]
    pointer_types = {
        **dict.fromkeys(roles, "*fp32"),
        "index_table": "*i64",
        "hparam_table": "*fp32",
        "num_tensors": "i32",
        "grad_scale_ptr": "*fp32",
        "skip_ptr": "*i1",
    }
    signature = {name: pointer_types.get(name, "constexpr") for name in names}
    assert {name for name, kind in signature.items() if kind == "constexpr"} == set(kwargs)
    source = ASTSource(
        fn=_adam_fp32_kernel,
        signature=signature,
        constexprs=kwargs,
        attrs={(names.index(name),): [["tt.divisibility", 16]] for name in marked},
    )
    asm = triton.compile(source, target=target, options=options).asm
    assert f'ttg.target = "cuda:{target.arch}"' in asm["ttgir"], f"not compiled for sm_{target.arch}"
    ops = collections.Counter(_F32_OP.findall(asm["ptx"]))
    assert set(ops) <= _EXACT_OPS, ops
    lanes = collections.Counter()
    for op, count in ops.items():
        lanes[op.split(".")[0]] += count * (2 if op.endswith("x2") else 1)
    elements = lanes["sqrt"]
    assert elements and lanes == {
        "fma": 3 * elements,
        "mul": (5 + has_scale) * elements,
        "add": elements,
        "sqrt": elements,
        "div": elements,
    }, ops


def test_fused_fp32_step_matches_the_eager_cuda_step_interpreted():
    assert probe_findings(_PROBE, _MARKER) == []


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
