"""Preflight only: run in a fresh process on the source commit, before the kit.

Exercise the real Hopper dispatch (fla #640); no device or version overrides.
The closed form probes two key tiles with a live inter-chunk term. The floating
cases compare the released shape and Halo's awkward edge cases with fp64.
"""

import json
import os
from functools import wraps
from unittest.mock import patch


def dg(t, a, b):
    # q_t has (1,2), k_{t-1} has (1,4) at the same coordinates. dh contributes
    # -(1-4)*b*(1+t%2); the last token also gets sum_s k_s.dk_inter_s = -288b.
    return 3 * b * (1 + t % 2) - (9 * a if t == 0 else 0) + (9 * a - 288 * b if t == 63 else 0)


def exact(torch, run, control):
    opts = {"device": "cuda", "dtype": torch.bfloat16}
    eye = torch.eye(64, **opts)
    row = torch.arange(64, device="cuda")
    a = torch.zeros_like(row) if control else 1 + row % 2
    b = 1 + row % 4
    q = torch.cat((eye, 2 * eye), 1)
    k = torch.cat((eye, 4 * eye), 1).roll(-1, 0)
    sign = torch.where(torch.arange(128, device="cuda") < 64, 1, -1)
    dh = (sign[None, :, None] * (1 + row % 2) * b[:, None, None]).float()
    bounds = (0, 64, 101, 165)
    shape = (1, bounds[-1], 64)
    call = {key: torch.zeros(*shape, width, **opts) for key, width in (("q", 128), ("k", 128), ("v", 64), ("do", 64))}
    states = torch.zeros(1, 3, 64, 128, 64, device="cuda")
    dq, dk = torch.zeros_like(call["q"]), torch.zeros_like(call["k"])
    gate = torch.zeros(*shape, device="cuda")
    expected = torch.zeros_like(gate)
    for index in (0, 2):
        start = bounds[index]
        sl = slice(start, start + 64)
        states[0, index] = dh
        call["q"][0, sl] = q[:, None, :]
        call["k"][0, sl] = k[:, None, :]
        call["v"][0, sl] = eye[:, None, :]
        call["do"][0, sl] = eye.roll(1, 0).tril(-1)[:, None, :] * a[:, None]
        dq[0, start + 1 : start + 64] = k[:-1, None, :] * a[:, None]
        dk[0, sl] = dh.permute(2, 0, 1)
        dk[0, start : start + 63] += q[1:, None, :] * a[:, None]
        expected[0, sl] = torch.stack([dg(t, a, b) for t in range(64)])
    got = run(
        **call,
        h=torch.zeros_like(states),
        dh=states,
        g=gate,
        scale=1.0,
        cu_seqlens=torch.tensor(bounds, device="cuda", dtype=torch.int32),
        chunk_size=64,
        state_v_first=False,
    )
    for actual, target in zip(got, (dq, dk, None, expected), strict=True):
        torch.testing.assert_close(actual, target, atol=0, rtol=0)
    return {"control": control, "checked": dq.numel() + dk.numel() + gate.numel()}


def floating(torch, run):
    from halo.kernels.gated_delta_backward import chunk_bwd_dqkwg_torch
    from tests.cpu.kernels.nemotron_mamba_reference import _DQKG_CASES, _FLA_RATIO, _dqkg_call, _err_ratio

    cases = dict(_DQKG_CASES)
    cases["lightning"] = dict(batch=1, length=173, bounds=(0, 1, 65, 102, 171, 173), state_v_first=False)
    metrics = {}
    for name, config in cases.items():
        release = name == "lightning"
        args = _dqkg_call(
            **config,
            heads=64 if release else 3,
            key_dim=128 if release else 80,
            value_dim=64 if release else 24,
            dtype=torch.bfloat16,
            seed=404,
        )
        if release:
            args["chunk_size"] = 64
            spans = [(0, 1), (1, 65), (65, 102), (102, 166), (166, 171), (171, 173)]
            gen = torch.Generator().manual_seed(544)
            for key in ("h", "dh"):
                args[key] = torch.randn(1, len(spans), 64, 128, 64, generator=gen)
            for start, end in spans:
                args["g"][0, start:end] = -torch.rand(end - start, 64, generator=gen).cumsum(0) * 0.4
        args = {k: v.cuda() if torch.is_tensor(v) else v for k, v in args.items()}
        got = run(**args)
        real = chunk_bwd_dqkwg_torch(
            **{k: x.double() if torch.is_tensor(x) and x.is_floating_point() else x for k, x in args.items()}
        )
        if got[2] is not None or real[2] is not None:
            raise RuntimeError("unexpected dw")
        ratios = {}
        for i, key in ((0, "dq"), (1, "dk"), (3, "dg")):
            if got[i].dtype != (torch.float32 if i == 3 else torch.bfloat16) or got[i].shape != real[i].shape:
                raise RuntimeError(f"{name}: wrong {key} layout")
            ratios[key] = _err_ratio(got[i], real[i])
            if not ratios[key] <= _FLA_RATIO:
                raise RuntimeError(f"{name}: {key} relative RMS {ratios[key]} exceeds {_FLA_RATIO}")
        metrics[name] = ratios
    return metrics


def main():
    import torch
    import triton
    from fla.ops.common import chunk_o

    from halo.kernels.fla_launch import apply_fla_launch_options
    from halo.kernels.gated_delta_backward import uses_torch_gated_backward
    from halo.kernels.scalar_gated_dqkg import TritonScalarGatedBackend

    if torch.cuda.get_device_capability() != (9, 0) or not uses_torch_gated_backward():
        raise RuntimeError("not the real SM90 fallback configuration")
    if {"HALO_FLA_TORCH_GATED_BACKWARD", "FLA_DISABLE_BACKEND_DISPATCH"}.intersection(os.environ):
        raise RuntimeError("non-default dispatch")
    original = TritonScalarGatedBackend.chunk_bwd_dqkwg
    calls = 0

    @wraps(original)
    def counted(*a, **kw):
        nonlocal calls
        calls += 1
        return original(*a, **kw)

    def run(**kwargs):
        before = calls
        result = chunk_o.chunk_bwd_dqkwg(**kwargs)
        if calls != before + 1:
            raise RuntimeError("did not run halo_triton exactly once")
        return result

    with patch.object(TritonScalarGatedBackend, "chunk_bwd_dqkwg", staticmethod(counted)):
        apply_fla_launch_options()
        controls = [exact(torch, run, state) for state in (True, False)]
        errors = floating(torch, run)
    print(json.dumps(dict(triton=triton.__version__, calls=calls, exact=controls, relative_rms=errors)), flush=True)


if __name__ == "__main__":
    main()
