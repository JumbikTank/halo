#!/usr/bin/env python
"""A reentrant checkpoint's recompute skips the forward GEMM of each layer's terminal projection, and under a replayed
EP combine the weighted unpermute's gather-sum (:mod:`halo.models.recompute_terminal`): fewer of both in the backward
than the recompute that runs them (``HALO_RECOMPUTE_TERMINAL=0``), and the same loss and gradients to the bit."""

import weakref
from functools import partial
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils.checkpoint import checkpoint
from transformers import Mistral4Config, Mistral4ForCausalLM, NemotronHConfig, NemotronHForCausalLM
from transformers.modeling_layers import GradientCheckpointingLayer
from transformers.models.mistral4 import modeling_mistral4 as mistral4_modeling
from transformers.models.nemotron_h import modeling_nemotron_h as nemotron_modeling

from halo.distributed.expert_parallel import config as ep_config_module
from halo.distributed.expert_parallel.deepep import dispatcher as ep_dispatcher
from halo.distributed.expert_parallel.families.mistral4 import EPMistral4MoELayer
from halo.distributed.expert_parallel.families.nemotron_h import EPNemotronHMoELayer
from halo.kernels import moe_permute
from halo.kernels.moe_permute import MoEWeightedUnpermute, MoEWeightedUnreadUnpermute, build_inv_map
from halo.models.families.mistral4 import apply_mistral4_patches
from halo.models.families.nemotron_h import apply_nemotron_h_patches
from halo.models.gradient_checkpointing import install_recompute_scopes, scoped_checkpoint_func
from halo.models.recompute_terminal import RECOMPUTE_TERMINAL_ENV, SkipFwdLinear, patch_terminal_skips
from tests.common.ep_stubs import LoopbackBackend
from tests.common.models import TINY_MISTRAL4_CONFIG, TINY_NEMOTRON_H_CONFIG
from tests.common.parallelism import single_process_ep_config

_GEMMS = frozenset({torch.ops.aten.mm.default, torch.ops.aten.addmm.default, torch.ops.aten.bmm.default})
_DTYPES = {"fp32": torch.float32, "bf16": torch.bfloat16}
# The MoE blocks: upstream's; EP layers at one rank, whose dispatch and combine are the identity; or EP layers whose
# dispatch and combine run (a loopback transport) and so replay in the recompute.
_MOE = ("upstream", "ep_identity", "ep_replayed")


@pytest.fixture(autouse=True)
def loopback_transport(monkeypatch):
    """DeepEP's index dtype without the native extension."""
    monkeypatch.setattr(ep_dispatcher, "deep_ep", lambda: SimpleNamespace(topk_idx_t=torch.int64))
    monkeypatch.setattr(ep_dispatcher, "_live_dispatchers", weakref.WeakValueDictionary())


class _GemmCount(TorchDispatchMode):
    """The dense GEMMs dispatched while active; a CPU backward, its recompute included, runs on the calling thread."""

    def __init__(self):
        super().__init__()
        self.count = 0

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        self.count += func in _GEMMS
        return func(*args, **(kwargs or {}))


def _step(model: nn.Module, forward, monkeypatch) -> tuple[torch.Tensor, dict[str, torch.Tensor], int, int]:
    """The loss, every parameter's gradient, and the GEMMs and gather-sums the backward ran."""
    model.zero_grad(set_to_none=True)
    loss = forward(model)
    gather_sums = []
    gather_reduce_rows = moe_permute.gather_reduce_rows
    monkeypatch.setattr(
        moe_permute, "gather_reduce_rows", lambda *args: gather_sums.append(1) or gather_reduce_rows(*args)
    )
    with _GemmCount() as gemms:
        loss.backward()
    monkeypatch.setattr(moe_permute, "gather_reduce_rows", gather_reduce_rows)
    grads = {name: p.grad for name, p in model.named_parameters() if p.grad is not None}
    return loss.detach(), grads, gemms.count, len(gather_sums)


def _skipped(build, forward, monkeypatch) -> tuple[int, int]:
    """Two copies of one model, the recompute without and with the skips: asserts the same loss and gradients to the
    bit, and returns how many GEMMs and gather-sums the skips saved."""
    monkeypatch.setenv(RECOMPUTE_TERMINAL_ENV, "0")
    reference_loss, reference_grads, reference_gemms, reference_sums = _step(build(), forward, monkeypatch)
    monkeypatch.delenv(RECOMPUTE_TERMINAL_ENV)
    loss, grads, gemms, sums = _step(build(), forward, monkeypatch)
    assert torch.equal(loss, reference_loss)
    assert grads.keys() == reference_grads.keys() and grads
    different = [name for name, grad in grads.items() if not torch.equal(grad, reference_grads[name])]
    assert not different, f"gradients that moved under the skips: {different}"
    return reference_gemms - gemms, reference_sums - sums


def _checkpointed(model: nn.Module, *, use_reentrant: bool = True) -> nn.Module:
    model.train()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": use_reentrant})
    install_recompute_scopes(model)
    return model


def _token_loss(vocab: int, model: nn.Module) -> torch.Tensor:
    input_ids = torch.randint(0, vocab, (2, 16), generator=torch.Generator().manual_seed(1))
    return model(input_ids=input_ids).logits.float().square().mean()


def _ep_layer(wrapper: type[nn.Module], block: nn.Module, moe: str) -> nn.Module:
    """``block`` under ``wrapper`` on the grouped path (as on SM90+), which runs the weighted unpermute."""
    with patch.object(ep_config_module, "supports_grouped_mm", return_value=True):
        layer = wrapper(block, single_process_ep_config(block.experts.num_experts, use_grouped_gemm=True))
    if moe == "ep_replayed":
        layer.dispatcher._noop = False
        layer.dispatcher.backend = LoopbackBackend(layer.dispatcher, [])
    return layer


def _nemotron(dtype: torch.dtype, moe: str, *, use_reentrant: bool = True) -> nn.Module:
    """The tiny hybrid: two Mamba blocks (``out_proj``), one attention block (``o_proj``) and three MoE blocks on a
    latent (``fc2_latent_proj`` and the shared expert's ``down_proj``)."""
    apply_nemotron_h_patches()
    torch.manual_seed(0)
    model = NemotronHForCausalLM(NemotronHConfig(**TINY_NEMOTRON_H_CONFIG)).to(dtype)
    if moe != "upstream":
        for block in model.model.layers:
            if isinstance(block.mixer, nemotron_modeling.NemotronHMoE):
                block.mixer = _ep_layer(EPNemotronHMoELayer, block.mixer, moe)
    return _checkpointed(model, use_reentrant=use_reentrant)


_MISTRAL4_CONFIG = {**TINY_MISTRAL4_CONFIG, "first_k_dense_replace": 1}


def _mistral4(dtype: torch.dtype, moe: str) -> nn.Module:
    """One dense layer (``down_proj``) and three MoE layers (the shared expert's ``down_proj``)."""
    apply_mistral4_patches()
    torch.manual_seed(0)
    model = Mistral4ForCausalLM(Mistral4Config(**_MISTRAL4_CONFIG)).to(dtype)
    if moe != "upstream":
        for layer in model.model.layers:
            if isinstance(layer.mlp, mistral4_modeling.Mistral4MoE):
                layer.mlp = _ep_layer(EPMistral4MoELayer, layer.mlp, moe)
    return _checkpointed(model)


@pytest.mark.parametrize("dtype", _DTYPES.values(), ids=_DTYPES.keys())
@pytest.mark.parametrize("moe", _MOE)
@pytest.mark.parametrize(
    ("build", "vocab", "terminals", "moe_layers"),
    [
        (_nemotron, TINY_NEMOTRON_H_CONFIG["vocab_size"], 2 + 1 + 3 * 2, 3),
        (_mistral4, _MISTRAL4_CONFIG["vocab_size"], 1 + 3, 3),
    ],
    ids=["nemotron_h", "mistral4"],
)
def test_the_recompute_skips_every_terminal_gemm_and_keeps_the_gradients(
    build, vocab, terminals, moe_layers, moe, dtype, monkeypatch
):
    """Each MoE layer's gather-sum is skipped only where the combine replays: at one rank the combine is the identity,
    and Nemotron-H's ``fc2_latent_proj`` saves the sum as its input."""
    skipped = _skipped(partial(build, dtype, moe), partial(_token_loss, vocab), monkeypatch)
    assert skipped == (terminals, moe_layers if moe == "ep_replayed" else 0)


def test_a_non_reentrant_recompute_runs_every_gemm(monkeypatch):
    """Its recompute only refills the first pass's saved tensors, which a skipped GEMM would save differently."""
    build = partial(_nemotron, torch.float32, "ep_replayed", use_reentrant=False)
    assert _skipped(build, partial(_token_loss, TINY_NEMOTRON_H_CONFIG["vocab_size"]), monkeypatch) == (0, 0)


_WIDTH = 32


class _Inner(GradientCheckpointingLayer):
    def __init__(self):
        super().__init__()
        self.up = nn.Linear(_WIDTH, 2 * _WIDTH, bias=False)
        self.proj = nn.Linear(2 * _WIDTH, _WIDTH, bias=False)

    def forward(self, x):
        return self.proj(F.gelu(self.up(x)))


class _OuterEndingInside(GradientCheckpointingLayer):
    """The terminal projection runs inside the inner checkpoint."""

    def __init__(self):
        super().__init__()
        self.inner = _Inner()

    def forward(self, x):
        return x + self.inner(x)


class _OuterEndingOutside(GradientCheckpointingLayer):
    """The terminal projection reads the inner checkpoint's output."""

    def __init__(self):
        super().__init__()
        self.inner = _Inner()
        self.out = nn.Linear(_WIDTH, _WIDTH, bias=False)

    def forward(self, x):
        return x + self.out(self.inner(x))


patch_terminal_skips(_OuterEndingInside, lambda layer: (layer.inner, layer.inner.proj))
patch_terminal_skips(_OuterEndingOutside, lambda layer: (layer.out,))


def _nested(outer_class: type[GradientCheckpointingLayer], inner_reentrant: bool) -> nn.Module:
    torch.manual_seed(0)
    model = nn.Sequential(outer_class(), outer_class())
    for outer in model:
        for layer, reentrant in ((outer, True), (outer.inner, inner_reentrant)):
            layer.gradient_checkpointing = True
            layer._gradient_checkpointing_func = scoped_checkpoint_func(partial(checkpoint, use_reentrant=reentrant))
    return model.train()


def _nested_loss(model: nn.Module) -> torch.Tensor:
    x = torch.randn(3, 5, _WIDTH, generator=torch.Generator().manual_seed(1), requires_grad=True)
    return model(x).square().mean()


@pytest.mark.parametrize("inner_reentrant", [True, False], ids=["inner_reentrant", "inner_non_reentrant"])
@pytest.mark.parametrize(
    ("outer_class", "skipped"), [(_OuterEndingOutside, 2), (_OuterEndingInside, 0)], ids=["outside", "inside"]
)
def test_a_skip_holds_only_in_the_checkpoint_that_registered_it(outer_class, skipped, inner_reentrant, monkeypatch):
    """A checkpoint nested in the layer runs its own scope, whose output is its own checkpoint's to keep: the outer
    recompute skips its projection after the inner checkpoint but not one inside it, whose first pass a non-reentrant
    inner recompute must refill as it saved it."""
    assert _skipped(partial(_nested, outer_class, inner_reentrant), _nested_loss, monkeypatch) == (skipped, 0)


@pytest.mark.parametrize("dtype", _DTYPES.values(), ids=_DTYPES.keys())
@pytest.mark.parametrize("weight_grad", [True, False], ids=["trained", "frozen"])
@pytest.mark.parametrize("shape", [(7, 48), (3, 5, 48), (2, 3, 4, 48)], ids=["2d", "3d", "4d"])
def test_skip_fwd_linear_takes_the_linear_gemms_gradients(shape, weight_grad, dtype):
    """The backward of a linear whose output reaches the loss through an add only, with and without the forward."""
    generator = torch.Generator().manual_seed(0)
    x = torch.randn(shape, generator=generator).to(dtype).requires_grad_()
    weight = torch.randn(80, shape[-1], generator=generator).to(dtype).requires_grad_(weight_grad)
    residual = torch.randn(*shape[:-1], 80, generator=generator).to(dtype)
    grad = torch.randn(*shape[:-1], 80, generator=generator).to(dtype)
    inputs = (x, weight) if weight_grad else (x,)
    expected = torch.autograd.grad(residual + F.linear(x, weight), inputs, grad)
    skipped = torch.autograd.grad(residual + SkipFwdLinear.apply(x, weight), inputs, grad)
    assert all(torch.equal(a, b) for a, b in zip(skipped, expected, strict=True))


class _ReplayedCombine(torch.autograd.Function):
    """``ReplayCombineFunction``'s shape at one rank: the first pass's result, read for nothing but its dtype, and the
    gradient back to the expert rows."""

    @staticmethod
    def forward(ctx, x, cached):
        return cached.clone()

    @staticmethod
    def backward(ctx, grad):
        return grad, None


@pytest.mark.parametrize("dtype", _DTYPES.values(), ids=_DTYPES.keys())
def test_an_unread_unpermute_keeps_both_gradients(dtype):
    generator = torch.Generator().manual_seed(0)
    tokens, top_k, hidden = 6, 3, 16
    sorted_token_idx = torch.randperm(tokens * top_k, generator=generator) % tokens
    inv_map = build_inv_map(sorted_token_idx, tokens, top_k)
    rows = torch.randn(tokens * top_k, hidden, generator=generator).to(dtype)
    gates = torch.rand(tokens * top_k, generator=generator).to(dtype)
    upstream = torch.randn(tokens, hidden, generator=generator).to(dtype)
    first_pass = MoEWeightedUnpermute.apply(rows, gates, sorted_token_idx, inv_map)

    def gradients(unpermute):
        expert_out, weights = rows.clone().requires_grad_(), gates.clone().requires_grad_()
        out = unpermute.apply(expert_out, weights, sorted_token_idx, inv_map)
        assert (out.shape, out.dtype) == (first_pass.shape, first_pass.dtype)
        return torch.autograd.grad(_ReplayedCombine.apply(out, first_pass), (expert_out, weights), upstream)

    assert all(
        torch.equal(a, b)
        for a, b in zip(gradients(MoEWeightedUnreadUnpermute), gradients(MoEWeightedUnpermute), strict=True)
    )


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
