"""Hopper postflight, separate from the kit: random one-layer Qwen, dimensions from the pinned 4B config."""

import json

SHAPES = ((2,), (2, 2), (1, 1, 65), (1279,), (2, 1278), (2047,), (1, 2047), (2047, 2048), (3, 2046, 2046))


def main():
    import torch
    from transformers import Qwen3Config, Qwen3ForCausalLM
    from halo.models.gradient_checkpointing import enable_scoped_gradient_checkpointing
    from halo.models.gradient_checkpointing_plan import checkpointing_off
    from halo.models.packed_decoder_layers import PackedLayers

    torch.manual_seed(72013)
    config = Qwen3Config.from_pretrained('/cache13/snapshot', local_files_only=True)
    assert (config.hidden_size, config.intermediate_size, config.num_attention_heads, config.num_key_value_heads,
            config.head_dim, config.attention_dropout) == (2560, 9728, 32, 8, 128, 0.0)
    config.num_hidden_layers = 1
    config.layer_types = ['full_attention']
    config.vocab_size = 64
    config.bos_token_id, config.eos_token_id, config.pad_token_id = 1, 2, 0
    config.use_cache = False
    # The control runs the Transformers class with explicit triangular SDPA masks on separate documents.
    config._attn_implementation = 'sdpa'
    model = Qwen3ForCausalLM(config).to(device='cuda', dtype=torch.bfloat16).train()
    enable_scoped_gradient_checkpointing(model, gradient_checkpointing_kwargs={'use_reentrant': True})
    layer, = model.model.layers
    weights = list(layer.named_parameters())
    packed = PackedLayers(model)
    assert packed.serves(4095) and not packed.serves(4096)
    original = layer.__dict__.get('forward')
    with packed.scope():
        assert layer.gradient_checkpointing and layer.__dict__.get('forward') is original
    results = []
    for shape in SHAPES:
        total = sum(shape)
        assert packed.serves(total)
        hidden = torch.randn(1, total, config.hidden_size, device='cuda', dtype=torch.bfloat16, requires_grad=True)
        pos = torch.cat([torch.arange(size) for size in shape]).unsqueeze(0).cuda()
        rope = model.model.rotary_emb(hidden, pos)
        cu = torch.tensor((0, *shape)).cumsum(0).to('cuda', torch.int32)
        cotangent = torch.randn_like(hidden)
        first = total - shape[-1]
        cotangent[:, :first].zero_()
        with checkpointing_off([layer]), packed.scope():
            assert layer.__dict__.get('forward') is not original
            out = layer(hidden, position_embeddings=rope, cu_seq_lens_q=cu, max_length_q=max(shape))
        out.backward(cotangent)
        assert layer.gradient_checkpointing and layer.__dict__.get('forward') is original
        assert not torch.count_nonzero(hidden.grad[:, :first]).item(), 'cross-document gradient'
        assert hidden.grad[:, first:].norm().item() > 0
        actual = [out.detach(), hidden.grad, *(p.grad for _, p in weights)]
        hidden.grad = None
        layer.zero_grad(set_to_none=True)
        parts = []
        start = 0
        for n in shape:
            index = slice(start, start + n)
            mask = torch.ones(1, 1, n, n, device='cuda', dtype=torch.bool).tril()
            parts.append(layer(hidden[:, index], attention_mask=mask,
                               position_embeddings=tuple(x[:, index] for x in rope)))
            start += n
        reference = torch.cat(parts, dim=1)
        reference.backward(cotangent)
        expected = [reference.detach(), hidden.grad, *(p.grad for _, p in weights)]
        labels = ['out', 'input_grad', *(k for k, _ in weights)]
        deltas = {}
        for name, found, ref in zip(labels, actual, expected, strict=True):
            assert found.shape == ref.shape and found.dtype == ref.dtype
            baseline = ref.float()
            rel = found.float().sub_(baseline).norm() / baseline.norm().clamp_min(1e-12)
            assert torch.isfinite(rel).item(), f'{name}: not finite'
            deltas[name] = rel.item()
        results.append({'lengths': shape, 'relative_l2': deltas, 'prefix_grad_zero': first > 0})
        layer.zero_grad(set_to_none=True)
    print(json.dumps({'torch': torch.__version__, 'results': results}), flush=True)


if __name__ == '__main__':
    main()
