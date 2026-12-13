#!/usr/bin/env python
"""On Blackwell, ``chunk_simple_gla`` under the FLA autotune guard (``halo/kernels/fla_sm100_guard.py``) matches the
fp32 recurrence per document, forward and backward, at Nemotron-H's Mamba scan layout (bf16 q/k/v, a per-token fp32
log decay, packed documents), and repeats bit for bit. Every config the guard keeps for the two state kernels is
held to the same bar one at a time. The configs it drops (``num_warps > num_stages``) run once each for the log:
whether Triton 3.6 miscompiles these kernels at them on this device (fla-org/flash-linear-attention#790) is what
the sweep reports, not what it asserts.
"""

import os
import sys

import torch
import torch.nn.functional as F
from fla.ops.simple_gla import chunk_simple_gla
from fla.ops.simple_gla.naive import naive_recurrent_simple_gla

from halo.kernels.fla_launch import triton_autotuner
from halo.kernels.fla_sm100_guard import GUARDED_KERNELS, GUARDED_MAJORS, install_fla_sm100_autotune_guard
from tests.common.harness import gpu_test_main, record_check
from tests.common.numerics import cos_sim, fro_rel_err, max_abs_rel_err
from tests.common.rank_log import log

SEED = 1234
# A Nemotron-H Mamba layer: the state width (ssm_state_size, B and C repeated to the heads) and the head dim.
HEADS, KEY_DIM, HEAD_DIM = 16, 128, 64
# One packed row of four documents, the layout the packed DPO and GRPO rows run.
CU_SEQLENS = (0, 896, 2048, 3584, 4096)
REPEATS = 10
# bf16 inputs against the fp32 recurrence, as tests/gpu/kernels/test_fla_simple_gla.py bars them.
TOL_O_MAXREL = 2e-2
TOL_GRAD_COS = 0.9999
TOL_GRAD_FRO = 2e-2
OP_INPUTS = ("q", "k", "v", "g")
GRADS = tuple(f"d{name}" for name in OP_INPUTS)
STATE_KERNELS = ("chunk_fwd_kernel_h", "chunk_bwd_kernel_dh")


def _inputs(device) -> dict[str, torch.Tensor]:
    """``g`` is ``A dt``: a negative fp32 log decay per token and head, as the scan's discretization hands it over."""
    gen = torch.Generator(device="cpu").manual_seed(SEED)
    total = CU_SEQLENS[-1]
    a = -torch.empty(HEADS).uniform_(1, 16, generator=gen)
    dt = F.softplus(torch.randn(1, total, HEADS, generator=gen) - 4.0)
    leaves = {
        "q": torch.randn(1, total, HEADS, KEY_DIM, generator=gen).to(torch.bfloat16),
        "k": (torch.randn(1, total, HEADS, KEY_DIM, generator=gen) * KEY_DIM**-0.5).to(torch.bfloat16),
        "v": torch.randn(1, total, HEADS, HEAD_DIM, generator=gen).to(torch.bfloat16),
        "g": a * dt,
        "do": torch.randn(1, total, HEADS, HEAD_DIM, generator=gen),
    }
    return {name: tensor.to(device) for name, tensor in leaves.items()}


def _fresh(leaves, dtype=None) -> dict[str, torch.Tensor]:
    return {name: leaves[name].detach().to(dtype or leaves[name].dtype).clone().requires_grad_() for name in OP_INPUTS}


def _run(leaves) -> dict[str, torch.Tensor]:
    """As halo's scan calls it: scale 1, the documents by ``cu_seqlens``."""
    inputs = _fresh(leaves)
    cu_seqlens = torch.tensor(CU_SEQLENS, device=leaves["q"].device, dtype=torch.long)
    o, _ = chunk_simple_gla(inputs["q"], inputs["k"], inputs["v"], g=inputs["g"], scale=1.0, cu_seqlens=cu_seqlens)
    (o.float() * leaves["do"]).sum().backward()
    return {"o": o.detach(), **{f"d{name}": inputs[name].grad for name in OP_INPUTS}}


def _reference(leaves) -> dict[str, torch.Tensor]:
    """FLA's naive recurrence in fp32, one document at a time from a zero state."""
    inputs = _fresh(leaves, torch.float32)
    outputs = [
        naive_recurrent_simple_gla(*(inputs[name][:, s:e] for name in OP_INPUTS), scale=1.0, output_final_state=False)[
            0
        ]
        for s, e in zip(CU_SEQLENS[:-1], CU_SEQLENS[1:], strict=True)
    ]
    o = torch.cat(outputs, dim=1)
    (o * leaves["do"]).sum().backward()
    return {"o": o.detach(), **{f"d{name}": inputs[name].grad for name in OP_INPUTS}}


def _errors(result, reference) -> tuple[float, float, float]:
    """(o max-rel, worst gradient cosine, worst gradient Frobenius error)."""
    return (
        max_abs_rel_err(result["o"], reference["o"]),
        min(cos_sim(result[name], reference[name], label=name) for name in GRADS),
        max(fro_rel_err(result[name], reference[name]) for name in GRADS),
    )


def _passes(errors) -> bool:
    rel, cos, fro = errors
    return rel < TOL_O_MAXREL and cos > TOL_GRAD_COS and fro < TOL_GRAD_FRO


def _tuners() -> dict:
    return {name: triton_autotuner(getattr(module, name)) for module, name in GUARDED_KERNELS}


def _reset_caches() -> None:
    for tuner in _tuners().values():
        tuner.cache = {}


def _check_guarded(leaves, reference) -> None:
    _reset_caches()
    first = _run(leaves)
    stable = all(
        torch.equal(again[name], first[name]) for again in (_run(leaves) for _ in range(REPEATS)) for name in first
    )
    picks = {name: tuner.best_config for name, tuner in _tuners().items()}
    for name, config in picks.items():
        log(f"  {name}: picked num_warps={config.num_warps} num_stages={config.num_stages}")
    errors = _errors(first, reference)
    log(f"  guarded: stable={stable} o max-rel={errors[0]:.2e} grad cos={errors[1]:.6f} grad fro={errors[2]:.2e}")
    unsafe = {name: config for name, config in picks.items() if config.num_warps > config.num_stages}
    assert not unsafe, f"the guard let these picks through: {unsafe}"
    assert stable, f"the guarded op is not repeatable over {REPEATS} calls"
    assert _passes(errors), f"the guarded op misses the fp32 recurrence: {errors}"


def _sweep(leaves, reference, kernel: str) -> None:
    """Each of ``kernel``'s configs alone, at the tile size its guarded pick took."""
    tuner = _tuners()[kernel]
    full, guard = list(tuner.configs), tuner.early_config_prune
    tile = tuner.best_config.kwargs
    failed_kept = []
    try:
        tuner.early_config_prune = None
        for config in (c for c in full if c.kwargs == tile):
            tuner.configs, tuner.cache = [config], {}
            errors = _errors(_run(leaves), reference)
            kept = config.num_warps <= config.num_stages
            log(
                f"  {kernel} num_warps={config.num_warps} num_stages={config.num_stages} "
                f"({'kept' if kept else 'dropped'}): o max-rel={errors[0]:.2e} grad cos={errors[1]:.6f} "
                f"grad fro={errors[2]:.2e}{'' if _passes(errors) else '  MISSES'}"
            )
            if kept and not _passes(errors):
                failed_kept.append((config.num_warps, config.num_stages, errors))
    finally:
        tuner.configs, tuner.early_config_prune, tuner.cache = full, guard, {}
    assert not failed_kept, f"{kernel}: configs the guard keeps miss the fp32 recurrence: {failed_kept}"


@gpu_test_main(exact_world_size=1, partial_state=False, prefix="test_fla_sm100_guard")
def run(ctx) -> dict:
    checks: dict[str, bool] = {}
    # An empty cache, so every config compiles and tunes here.
    os.environ["TRITON_CACHE_DIR"] = os.path.join(ctx.cache_dir, "triton")
    torch.cuda.set_device(ctx.device)
    install_fla_sm100_autotune_guard()
    leaves = _inputs(ctx.device)
    reference = _reference(leaves)
    log("\n--- chunk_simple_gla under the guard ---")
    record_check(checks, "guarded_op_exact_and_repeatable", lambda: _check_guarded(leaves, reference))
    for kernel in STATE_KERNELS:
        log(f"\n--- {kernel}, one config at a time ---")
        record_check(checks, f"{kernel}_kept_configs_exact", lambda kernel=kernel: _sweep(leaves, reference, kernel))
    return {"checks": checks}


if __name__ == "__main__":
    if torch.cuda.get_device_capability()[0] not in GUARDED_MAJORS:
        log("SKIP: the guard applies to Blackwell (compute capability 10.x and 11.x) only")
        sys.exit(0)
    run()
