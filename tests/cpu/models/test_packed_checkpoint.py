"""A packed layer must not replace a still-checkpointed transformers forward."""

from contextlib import nullcontext

import pytest
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

from halo.models.gradient_checkpointing import enable_scoped_gradient_checkpointing
from halo.models.gradient_checkpointing_plan import checkpointing_off
from halo.models.packed_decoder_layers import PackedLayers
from halo.trainers.grpo.offline.recompute_skip import layers_skipping_recompute


@pytest.mark.parametrize("reentrant", [False, True])
def test_packed_scope_respects_the_current_checkpoint_decision(reentrant):
    config = Qwen3Config(
        hidden_size=64,
        intermediate_size=96,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        num_hidden_layers=2,
        vocab_size=64,
        use_cache=False,
    )
    config._attn_implementation = "sdpa"
    with torch.device("meta"):
        model = Qwen3ForCausalLM(config).train()
        hidden = torch.randn(1, 7, 64, requires_grad=True)
        rotation = model.model.rotary_emb(hidden, torch.arange(7).unsqueeze(0))
        bounds = torch.tensor([0, 7], dtype=torch.int32)
    layers = list(model.model.layers)
    enable_scoped_gradient_checkpointing(model, gradient_checkpointing_kwargs={"use_reentrant": reentrant})
    assert not layers_skipping_recompute(model, 7)  # no CUDA budget on meta
    visits = []
    for i, layer in enumerate(layers):
        layer.mlp.register_forward_pre_hook(lambda *_, index=i: visits.append(index))

    # Trace through the registered FA3 shape kernels; no CUDA or Inductor required.
    with torch.compiler.set_stance("default", force_backend="eager"):
        packed = PackedLayers(model)
        for skip in (False, True, False):
            visits.clear()
            with checkpointing_off(layers) if skip else nullcontext(), packed.scope():
                out = hidden
                for layer in layers:
                    out = layer(out, position_embeddings=rotation, cu_seq_lens_q=bounds, max_length_q=7)
            out.sum().backward()
            # Eager MLPs run once forward and once on replay. Compiled layers fuse them.
            assert [visits.count(i) for i in range(len(layers))] == [0 if skip else 2] * len(layers)
            assert all(layer.gradient_checkpointing for layer in layers)
