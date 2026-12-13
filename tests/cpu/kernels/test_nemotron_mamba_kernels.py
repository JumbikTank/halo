#!/usr/bin/env python
"""Nemotron-H's fused Mamba kernels and Droptops' dq/dk/dg kernel under Triton's interpreter, each in a fresh process,
against the torch they replace (``tests/cpu/kernels/nemotron_mamba_reference.py``); fla's backend order and the
kernels' gates in this process."""

import pytest
import torch
import transformers.models.nemotron_h.modeling_nemotron_h as nemotron_modeling
from fla import backends as fla_backends
from fla.ops.common import chunk_o
from fla.ops.common.backends.tilelang import CommonTileLangBackend

from halo.kernels import nemotron_mamba
from halo.kernels.fla_launch import apply_fla_launch_options
from halo.kernels.gated_delta_backward import TorchGatedBackwardBackend
from halo.kernels.scalar_gated_dqkg import TritonScalarGatedBackend
from halo.models.families import nemotron_h
from tests.common.repo import probe_findings

_MARKER = "NEMOTRON_MAMBA_FINDINGS:"
_PROBE = """
import os
os.environ["TRITON_INTERPRET"] = "1"
from tests.cpu.kernels.nemotron_mamba_reference import {check}
print({marker!r} + "|".join({check}()))
"""
HOPPER_TRITON_3_6 = {"IS_NVIDIA_HOPPER": True, "TRITON_ABOVE_3_4_0": True, "TRITON_ABOVE_3_7_1": False}


def _findings(check: str) -> list[str]:
    return probe_findings(_PROBE.format(check=check, marker=_MARKER), _MARKER)


def test_the_kernels_round_as_torch_casts():
    """bf16 by bit arithmetic, as the interpreter truncates a bf16 cast and the GPU rounds it to nearest-even."""
    assert _findings("rounding_findings") == []


def test_the_dqkg_kernel_matches_the_torch_stand_in_and_float64():
    """Dense rows with a partial chunk and packed segments (one empty), fla's ``[K, V]`` states and Droptops' ``[V, K]``,
    two key blocks and widths under one tile."""
    assert _findings("dqkg_findings") == []


def test_flas_dispatch_takes_the_triton_kernel_only_for_its_calls():
    assert _findings("dispatch_findings") == []


def test_the_discretization_rounds_where_the_eager_region_does():
    """The release's bf16 step (past softplus' threshold and far below zero), an fp32 one under a finite clamp, and an
    fp32 bias on a bf16 step without softplus: outputs and every input's gradient."""
    assert _findings("discretize_findings") == []


def test_the_skip_is_eagers_bit_for_bit():
    assert _findings("skip_findings") == []


def test_the_gated_norm_matches_upstream():
    assert _findings("norm_findings") == []


def test_the_mamba_block_with_every_kernel_matches_the_torch_regions():
    """Output and every gradient of a tiny Nemotron-H Mamba block on packed and plain rows, fp32 and bf16."""
    assert _findings("block_findings") == []


def _call(**overrides) -> dict:
    tensor = lambda *shape, dtype=torch.bfloat16: torch.zeros(*shape, dtype=dtype)  # noqa: E731
    call = {
        "q": tensor(1, 64, 2, 32),
        "k": tensor(1, 64, 2, 32),
        "v": tensor(1, 64, 2, 16),
        "do": tensor(1, 64, 2, 16),
        "h": tensor(1, 1, 2, 32, 16, dtype=torch.float32),
        "dh": tensor(1, 1, 2, 32, 16, dtype=torch.float32),
        "g": tensor(1, 64, 2, dtype=torch.float32),
        "scale": 1.0,
        "chunk_size": 64,
    }
    return call | overrides


@pytest.mark.parametrize(
    ("overrides", "accepted"),
    [
        ({}, True),
        ({"g": None}, False),
        ({"g_gamma": torch.zeros(2)}, False),
        ({"w": torch.zeros(1, 64, 2, 32, dtype=torch.bfloat16)}, False),
        ({"v": torch.zeros(1, 64, 4, 16, dtype=torch.bfloat16)}, False),
        ({"scale": 32**-0.5}, False),
        ({"scale": None}, False),
        ({"q": torch.zeros(1, 64, 2, 32), "k": torch.zeros(1, 64, 2, 32)}, False),
        ({"chunk_size": 48}, False),
    ],
    ids=[
        "nemotron_scan",
        "ungated",
        "g_gamma",
        "delta_rule_w",
        "grouped_value_heads",
        "scaled",
        "default_scale",
        "fp32_operands",
        "odd_chunk",
    ],
)
def test_the_triton_verifier_takes_the_scalar_gated_scale_1_call(monkeypatch, overrides, accepted):
    for name, value in HOPPER_TRITON_3_6.items():
        monkeypatch.setattr(chunk_o, name, value)
    monkeypatch.setattr("halo.kernels.scalar_gated_dqkg.KERNEL_DEVICE_TYPES", ("cuda", "cpu"))
    verdict, reason = TritonScalarGatedBackend().chunk_bwd_dqkwg_verifier(**_call(**overrides))
    assert verdict is accepted and (reason is None) is accepted, reason


@pytest.mark.parametrize(
    ("flags", "devices", "env", "reason"),
    [
        ({**HOPPER_TRITON_3_6, "TRITON_ABOVE_3_7_1": True}, ("cuda", "cpu"), None, "fla runs its own"),
        (HOPPER_TRITON_3_6, ("cuda",), None, "runs on cuda"),
        (HOPPER_TRITON_3_6, ("cuda", "cpu"), "1", "HALO_FLA_TORCH_GATED_BACKWARD=1"),
    ],
    ids=["fla_kernel_sound", "not_a_kernel_device", "torch_switch"],
)
def test_the_triton_verifier_leaves_the_rest_to_the_next_backend(monkeypatch, flags, devices, env, reason):
    for name, value in flags.items():
        monkeypatch.setattr(chunk_o, name, value)
    monkeypatch.setattr("halo.kernels.scalar_gated_dqkg.KERNEL_DEVICE_TYPES", devices)
    if env is not None:
        monkeypatch.setenv("HALO_FLA_TORCH_GATED_BACKWARD", env)
    verdict, why = TritonScalarGatedBackend().chunk_bwd_dqkwg_verifier(**_call())
    assert verdict is False and reason in why


def test_fla_tries_tilelang_then_the_triton_kernel_then_torch():
    apply_fla_launch_options()
    order = [backend.backend_type for backend in fla_backends._get_operation_registry("common")._get_sorted_backends()]
    expected = [CommonTileLangBackend.backend_type, "halo_triton", "halo_torch"]
    assert [backend for backend in order if backend in expected] == expected
    assert CommonTileLangBackend.priority < TritonScalarGatedBackend.priority < TorchGatedBackwardBackend.priority


@pytest.mark.parametrize(
    ("device_types", "dtypes", "features", "runs"),
    [
        (("cuda", "cpu"), (torch.float32, torch.bfloat16, torch.bfloat16), 64, True),
        (("cuda",), (torch.float32, torch.bfloat16, torch.bfloat16), 64, False),
        (("cuda", "cpu"), (torch.float64, torch.bfloat16, torch.bfloat16), 64, False),
        (("cuda", "cpu"), (torch.float32, torch.bfloat16, torch.bfloat16), 60, False),
    ],
    ids=["kernel_device", "cpu", "fp64_input", "partial_group"],
)
def test_the_patched_norm_takes_the_kernel_where_it_runs(monkeypatch, device_types, dtypes, features, runs):
    """Upstream's body anywhere else, bit for bit upstream's own."""
    monkeypatch.setattr(nemotron_mamba, "KERNEL_DEVICE_TYPES", device_types)
    x_dtype, gate_dtype, weight_dtype = dtypes
    x, gate = torch.randn(3, features, dtype=x_dtype), torch.randn(3, features, dtype=gate_dtype)
    weight = torch.randn(features, dtype=weight_dtype)
    assert nemotron_mamba.runs_gated_norm(x, gate, weight, 16) is runs
    if runs or features % 16:
        return
    monkeypatch.setattr(nemotron_modeling.NemotronHRMSNormGated, "forward", nemotron_h.UPSTREAM_GATED_NORM_FORWARD)
    nemotron_h._patch_gated_norm()
    norm = nemotron_modeling.NemotronHRMSNormGated(features, 16).to(weight_dtype)
    assert nemotron_modeling.NemotronHRMSNormGated.forward is not nemotron_h.UPSTREAM_GATED_NORM_FORWARD
    assert torch.equal(norm(x, gate), nemotron_h.UPSTREAM_GATED_NORM_FORWARD(norm, x, gate))


def test_the_kernels_refuse_a_dtype_they_do_not_round():
    with pytest.raises(TypeError, match="fp32, bf16 or fp16"):
        nemotron_mamba._kind(torch.float64)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
