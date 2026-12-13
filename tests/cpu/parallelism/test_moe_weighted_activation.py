"""The routing weight applied in the expert activation (``MoEWeightedActivation``) against the weighted unpermute it
replaces: the same forward and gradients in float64 on GptOss (biases, clamped GLU), Gemma 4 (GEGLU), Nemotron-H
(gateless relu2) and Inkling 2 (softcapped SwiGLU, frozen experts), with the ``[S*k, H]`` expert outputs left
unsaved."""

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers.models.gemma4.configuration_gemma4 import Gemma4TextConfig
from transformers.models.gemma4.modeling_gemma4 import Gemma4TextExperts
from transformers.models.gpt_oss.configuration_gpt_oss import GptOssConfig
from transformers.models.gpt_oss.modeling_gpt_oss import GptOssMLP
from transformers.models.inkling2.configuration_inkling2 import Inkling2TextConfig
from transformers.models.inkling2.modeling_inkling2 import Inkling2SparseMoeBlock
from transformers.models.nemotron_h.configuration_nemotron_h import NemotronHConfig
from transformers.models.nemotron_h.modeling_nemotron_h import NemotronHMoE

from halo.distributed.expert_parallel.families.gemma4 import EPGemma4MoELayer
from halo.distributed.expert_parallel.families.gpt_oss import EPGptOssMoELayer
from halo.distributed.expert_parallel.families.inkling2 import EPInkling2MoELayer
from halo.distributed.expert_parallel.families.nemotron_h import EPNemotronHMoELayer
from halo.distributed.expert_parallel.moe_layer import compute
from halo.kernels.moe_permute import MoEExpertBiasGather, MoEWeightedActivation
from tests.common.ep_stubs import stubbed_rank_ep_layer
from tests.cpu.kernels.test_grouped_mm_backward import _reference_grouped_mm

E, H, M, K = 4, 16, 8, 2  # experts, hidden, expert width, top_k
TOKENS = 12
# Inside the fixture's activation scale (the release's 7.0 never clamps here), so the clamp's zero gradient is reached.
_GPTOSS_LIMIT = 0.5
_COMMON = {"num_hidden_layers": 1, "num_attention_heads": 2, "num_key_value_heads": 1, "vocab_size": 32}
# Float64 rounding of a reordered sum: the two placements multiply the same terms in another order.
_RTOL, _ATOL = 1e-10, 1e-12


def _gpt_oss() -> nn.Module:
    block = GptOssMLP(
        GptOssConfig(hidden_size=H, intermediate_size=M, num_local_experts=E, num_experts_per_tok=K, **_COMMON)
    )
    block.experts.limit = _GPTOSS_LIMIT
    return block


def _gemma4() -> nn.Module:
    return Gemma4TextExperts(
        Gemma4TextConfig(
            hidden_size=H,
            intermediate_size=4 * H,
            moe_intermediate_size=M,
            num_experts=E,
            num_experts_per_tok=K,
            **_COMMON,
        )
    )


def _nemotron_h() -> nn.Module:
    """A latent narrower than the hidden state, which is the width the experts run at."""
    return NemotronHMoE(
        NemotronHConfig(
            hidden_size=H,
            n_routed_experts=E,
            num_experts_per_tok=K,
            moe_latent_size=H // 2,
            moe_intermediate_size=M,
            moe_shared_expert_intermediate_size=M,
            n_group=1,
            topk_group=1,
            mlp_hidden_act="relu2",
            layers_block_type=["moe"],
            **_COMMON,
        ),
        layer_idx=0,
    )


def _inkling2() -> nn.Module:
    return Inkling2SparseMoeBlock(
        Inkling2TextConfig(
            hidden_size=H,
            moe_intermediate_size=M,
            n_routed_experts=E,
            num_experts_per_tok=K,
            route_scale=2.5,
            mlp_gate_softcap=0.5,
            mlp_up_softcap=0.3,
            hidden_act="silu",
            **_COMMON,
        )
    )


# (EP layer, block factory, whether the experts train).
FAMILIES = {
    "gpt_oss": (EPGptOssMoELayer, _gpt_oss, True),
    "gemma4": (EPGemma4MoELayer, _gemma4, True),
    "nemotron_h": (EPNemotronHMoELayer, _nemotron_h, True),
    "inkling2_frozen": (EPInkling2MoELayer, _inkling2, False),
}


@pytest.fixture(autouse=True)
def _reference_kernel(monkeypatch):
    monkeypatch.setattr(F, "grouped_mm", _reference_grouped_mm)


def _layer(family: str):
    layer_cls, factory, trains = FAMILIES[family]
    torch.manual_seed(0)
    block = factory().double()
    for parameter in block.parameters():
        nn.init.normal_(parameter, std=0.3)
    layer = stubbed_rank_ep_layer(layer_cls, block, 1, 1, 0, grouped=True)
    for _, parameter in layer.expert_named_params():
        parameter.requires_grad_(trains)
    return layer


def _routed(layer, seed: int = 1):
    """``(tokens, router, local ids, weights)``: a float64 softmax-over-top-k router, so the weights' gradient reaches
    a parameter as it reaches a family's router."""
    generator = torch.Generator().manual_seed(seed)
    tokens = torch.randn(TOKENS, layer.hidden_dim, dtype=torch.float64, generator=generator, requires_grad=True)
    router = torch.randn(layer.hidden_dim, E, dtype=torch.float64, generator=generator, requires_grad=True)
    top, experts = (tokens @ router).topk(K, dim=-1)
    return tokens, router, experts, top.softmax(-1)


def _forward(layer, weighted: bool, monkeypatch, seed: int = 1):
    monkeypatch.setattr(compute, "_WEIGHTED_ACTIVATION", weighted)
    tokens, router, experts, weights = _routed(layer, seed)
    out = layer._compute_experts_grouped(tokens, experts, weights, torch.float64, recv_counts=None)
    return out, {"tokens": tokens, "router": router, **dict(layer.expert_named_params())}


def _gradients(layer, weighted: bool, monkeypatch) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    out, inputs = _forward(layer, weighted, monkeypatch)
    trained = {name: tensor for name, tensor in inputs.items() if tensor.requires_grad}
    grad_out = torch.randn(out.shape, dtype=out.dtype, generator=torch.Generator().manual_seed(2))
    grads = torch.autograd.grad(out, list(trained.values()), grad_out)
    return out.detach(), dict(zip(trained, grads, strict=True))


@pytest.mark.parametrize("family", tuple(FAMILIES))
def test_the_weighted_activation_matches_the_weighted_unpermute_in_float64(monkeypatch, family):
    """Input, router, expert-weight and expert-bias gradients alike; frozen experts take none."""
    layer = _layer(family)
    assert layer._uses_weighted_activation()
    expected_out, expected = _gradients(layer, False, monkeypatch)
    actual_out, actual = _gradients(layer, True, monkeypatch)

    torch.testing.assert_close(actual_out, expected_out, rtol=_RTOL, atol=_ATOL)
    assert actual.keys() == expected.keys()
    assert expected["router"].abs().max() > 1e-3, "the routing weights carried no gradient to compare"
    for name, grad in expected.items():
        torch.testing.assert_close(
            actual[name], grad, rtol=_RTOL, atol=_ATOL, msg=lambda text, name=name: f"{name}: {text}"
        )
    if family == "gpt_oss":
        assert {"down_proj_bias", "gate_proj_gmm_bias", "up_proj_gmm_bias"} <= expected.keys()
    if not FAMILIES[family][2]:
        assert expected.keys() == {"tokens", "router"}


def _saved_storages(layer, weighted: bool, monkeypatch) -> tuple[dict[int, int], torch.Tensor]:
    """``({storage pointer: bytes} of every non-parameter tensor the graph saves, the expert outputs)``."""
    parameters = {param.untyped_storage().data_ptr() for param in layer.parameters()}
    saved: dict[int, int] = {}

    def pack(tensor):
        storage = tensor.untyped_storage()
        if storage.data_ptr() not in parameters:
            saved[storage.data_ptr()] = storage.nbytes()
        return tensor

    expert_outs = []
    ffn = layer._grouped_expert_ffn

    def recording_ffn(*args, **kwargs):
        expert_outs.append(ffn(*args, **kwargs))
        return expert_outs[-1]

    with monkeypatch.context() as patch:
        patch.setattr(layer, "_grouped_expert_ffn", recording_ffn)
        with torch.autograd.graph.saved_tensors_hooks(pack, lambda tensor: tensor):
            out, _ = _forward(layer, weighted, patch)
    assert out.requires_grad and len(expert_outs) == 1
    return saved, expert_outs[0]


@pytest.mark.parametrize("family", tuple(FAMILIES))
def test_the_routing_weight_gradient_saves_no_expert_output(monkeypatch, family):
    """The old path saves the ``[S*k, H]`` expert outputs for it; the new one saves nothing that size in their place,
    only the unpermute's unit weights."""
    layer = _layer(family)
    old, old_expert_out = _saved_storages(layer, False, monkeypatch)
    new, new_expert_out = _saved_storages(layer, True, monkeypatch)
    expert_out_bytes = old_expert_out.untyped_storage().nbytes()
    assert old_expert_out.shape == (TOKENS * K, layer.hidden_dim)
    assert old_expert_out.untyped_storage().data_ptr() in old, "the old path's accounting missed its expert outputs"
    assert new_expert_out.untyped_storage().data_ptr() not in new
    unit_weights_bytes = TOKENS * K * torch.float64.itemsize
    assert sum(new.values()) <= sum(old.values()) - expert_out_bytes + unit_weights_bytes


@pytest.mark.parametrize("family", ("gpt_oss", "inkling2_frozen"))
def test_a_no_grad_forward_rounds_as_the_training_forward(family):
    """A reentrant checkpoint's first pass and GRPO's old log-probs run without grad; their output must be the one the
    graph is built for, bit for bit."""
    layer = _layer(family)
    tokens, _, experts, weights = _routed(layer)
    with torch.no_grad():
        inference = layer._compute_experts_grouped(tokens, experts, weights, torch.float64, recv_counts=None)
    training = layer._compute_experts_grouped(tokens, experts, weights, torch.float64, recv_counts=None)
    assert training.requires_grad
    assert torch.equal(inference, training.detach())


def _activation_inputs(*widths: int):
    generator = torch.Generator().manual_seed(3)
    return tuple(
        torch.randn(TOKENS, width, dtype=torch.float64, generator=generator, requires_grad=True) for width in widths
    )


@pytest.mark.parametrize(
    "activation",
    (lambda gate, up: F.silu(gate) * up, lambda gate, up: F.gelu(gate, approximate="tanh") * up),
    ids=("swiglu", "geglu"),
)
def test_the_weighted_activation_gradient_is_exact(activation):
    weights, gate, up = _activation_inputs(1, M, M)
    assert torch.autograd.gradcheck(
        lambda w, g, u: MoEWeightedActivation.apply(activation, w.squeeze(-1), g, u), (weights, gate, up)
    )


def test_the_weighted_activation_gradient_is_exact_over_one_input():
    weights, hidden = _activation_inputs(1, M)
    assert torch.autograd.gradcheck(
        lambda w, h: MoEWeightedActivation.apply(lambda x: F.relu(x).square(), w.squeeze(-1), h), (weights, hidden)
    )


def test_the_weighted_bias_gather_gradient_is_exact():
    generator = torch.Generator().manual_seed(4)
    eids = torch.randint(0, E, (TOKENS,), generator=generator)
    bias = torch.randn(E, H, dtype=torch.float64, generator=generator, requires_grad=True)
    weights = torch.rand(TOKENS, dtype=torch.float64, generator=generator, requires_grad=True)
    assert torch.autograd.gradcheck(lambda b, w: MoEExpertBiasGather.apply(b, eids, w), (bias, weights))


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
