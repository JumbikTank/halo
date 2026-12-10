"""The packed Qwen3 decoder layer offline GRPO compiles for a lone-document training forward: over a row of several
documents it gives transformers' own layer run on each document alone, output and every gradient, so the fused math
reorders nothing a document can see. Float64 through a reference varlen attention on both sides. Its gate refuses the
layers it does not compute, and its op pair's fake kernels give the shapes FA3 returns."""

import itertools

import pytest
import torch
import torch.nn.functional as F
from torch._subclasses.fake_tensor import FakeTensorMode
from transformers import LlamaConfig, LlamaForCausalLM, Qwen3Config, Qwen3ForCausalLM
from transformers.models.qwen3.modeling_qwen3 import Qwen3DecoderLayer, Qwen3RotaryEmbedding

from halo.models.attention import fa3_varlen  # noqa: F401 — registers the halo:: op pair
from halo.models.packed_decoder_layers import _WEIGHTS, build_packed_layer, packed_layers_refusal

CONFIG = {
    "hidden_size": 64,
    "intermediate_size": 96,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "head_dim": 16,
    "num_hidden_layers": 2,
    "vocab_size": 64,
    "rms_norm_eps": 1e-6,
}
DOCUMENTS = (7, 3, 5)


def _varlen_attention(q, k, v, cu_seq_lens, max_length, scale):
    k, v = (x.repeat_interleave(q.shape[1] // x.shape[1], dim=1) for x in (k, v))
    documents = []
    for lo, hi in itertools.pairwise(cu_seq_lens.tolist()):
        q_doc, k_doc, v_doc = (x[lo:hi].transpose(0, 1) for x in (q, k, v))
        documents.append(
            F.scaled_dot_product_attention(q_doc, k_doc, v_doc, is_causal=True, scale=scale).transpose(0, 1)
        )
    return torch.cat(documents)


def _layer() -> tuple[Qwen3Config, Qwen3DecoderLayer]:
    config = Qwen3Config(**CONFIG)
    config._attn_implementation = "sdpa"
    torch.manual_seed(0)
    layer = Qwen3DecoderLayer(config, layer_idx=0).double()
    with torch.no_grad():
        for parameter in layer.parameters():
            parameter.copy_(torch.randn_like(parameter) * (0.3 if parameter.dim() > 1 else 1.0))
    return config, layer


def test_a_packed_row_gives_each_document_its_own_layer_output_and_gradients():
    config, layer = _layer()
    rotary = Qwen3RotaryEmbedding(config)
    hidden = torch.randn(1, sum(DOCUMENTS), config.hidden_size, dtype=torch.float64)
    upstream = torch.randn_like(hidden)
    positions = torch.cat([torch.arange(length) for length in DOCUMENTS]).unsqueeze(0)
    cos, sin = rotary(hidden, positions)
    weights = tuple(layer.get_submodule(name).weight for name in _WEIGHTS)

    reference_in = hidden.clone().requires_grad_()
    reference = torch.cat(
        [
            layer(document, position_embeddings=rotary(document, torch.arange(document.shape[1]).unsqueeze(0)))
            for document in reference_in.split(DOCUMENTS, dim=1)
        ],
        dim=1,
    )
    reference_grads = torch.autograd.grad((reference * upstream).sum(), (reference_in, *weights))

    packed = build_packed_layer(config, layer.self_attn.scaling, attention=_varlen_attention)
    packed_in = hidden.clone().requires_grad_()
    cu_seq_lens = torch.tensor([0, *itertools.accumulate(DOCUMENTS)], dtype=torch.int32)
    out = packed(packed_in, cos, sin, cu_seq_lens, max(DOCUMENTS), *weights)
    grads = torch.autograd.grad((out * upstream).sum(), (packed_in, *weights))

    torch.testing.assert_close(out, reference, rtol=1e-10, atol=1e-10)
    for name, grad, expected in zip(("hidden", *_WEIGHTS), grads, reference_grads, strict=True):
        torch.testing.assert_close(grad, expected, rtol=1e-9, atol=1e-9, msg=name)


def _model(config_cls=Qwen3Config, model_cls=Qwen3ForCausalLM, **overrides):
    model = model_cls(config_cls(**CONFIG | overrides))
    model.config._attn_implementation = "flash_attention_3"
    return model


def test_the_gate_admits_a_plain_qwen3_on_fa3():
    assert packed_layers_refusal(_model()) is None


@pytest.mark.parametrize(
    "model,refusal",
    [
        (lambda: _model(LlamaConfig, LlamaForCausalLM), "model type 'llama'"),
        (lambda: _model(attention_bias=True), "bias"),
        (lambda: _model(hidden_act="gelu"), "SiLU"),
        (lambda: _model(layer_types=["sliding_attention", "full_attention"], use_sliding_window=True), "sliding"),
    ],
)
def test_the_gate_refuses_a_layer_it_does_not_compute(model, refusal):
    assert refusal in packed_layers_refusal(model())


def test_the_gate_refuses_attention_other_than_fa3():
    model = _model()
    model.config._attn_implementation = "flash_attention_2"
    assert "flash_attention_2" in packed_layers_refusal(model)


def test_the_fake_kernels_give_fa3s_varlen_shapes():
    with FakeTensorMode():
        q = torch.empty(13, 4, 16, dtype=torch.bfloat16)
        k = v = torch.empty(13, 2, 16, dtype=torch.bfloat16)
        cu_seq_lens = torch.empty(3, dtype=torch.int32)
        out, lse = torch.ops.halo.fa3_causal_varlen_fwd(q, k, v, cu_seq_lens, 8, 0.25)
        dq, dk, dv = torch.ops.halo.fa3_causal_varlen_bwd(out, q, k, v, out, lse, cu_seq_lens, 8, 0.25)
    assert (out.shape, lse.shape, lse.dtype) == ((13, 4, 16), (4, 13), torch.float32)
    assert (dq.shape, dk.shape, dv.shape) == (q.shape, k.shape, v.shape)
