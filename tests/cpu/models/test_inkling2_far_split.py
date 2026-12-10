"""Inkling 2's far split of a full-attention layer: the band within the relative extent and the far part merged with
the sink by log-sum-exp give the full attention's output and every input gradient (queries, keys and values with
grouped heads, the relative logits and the sinks), in float64 over a batch of two rows, with a dense stand-in for
FA3's varlen kernels; so does the attention function, its band on FlexAttention, against the eager attention. The split
runs only on Hopper with FA3, on one unpadded document per row."""

from types import SimpleNamespace

import pytest
import torch
import transformers.models.inkling2.modeling_inkling2 as inkling2_modeling

from halo.models.attention import inkling2_far_split as far_split
from halo.models.attention import inkling2_relative_flex as kernel
from tests.cpu.models.test_inkling2_relative_flex import kernel_on_cpu

BATCH, HEADS, KV_HEADS, LENGTH, DIM, EXTENT = 2, 4, 2, 13, 8, 4
SCALE = DIM**-0.5


def _scores(q, k, bias, keep):
    """``[B, H, L, L]`` scores with the relative logits added within the extent, ``-inf`` outside ``keep``."""
    k = k.repeat_interleave(HEADS // KV_HEADS, dim=1)
    scores = q @ k.transpose(-1, -2) * SCALE
    i, j = torch.arange(LENGTH)[:, None], torch.arange(LENGTH)[None, :]
    distance = i - j
    in_extent = (distance >= 0) & (distance < EXTENT)
    scores = scores + torch.where(in_extent, bias.gather(-1, distance.clamp(0, EXTENT - 1).expand_as(scores)), 0.0)
    return scores.masked_fill(~keep(distance), float("-inf"))


def _reference(q, k, v, bias, sink):
    scores = _scores(q, k, bias, lambda d: d >= 0)
    probs = torch.cat([scores, sink.unsqueeze(-1)], dim=-1).softmax(-1)[..., :-1]
    return probs @ v.repeat_interleave(HEADS // KV_HEADS, dim=1)


def _band(q, k, v, bias):
    scores = _scores(q, k, bias, lambda d: (d >= 0) & (d < EXTENT))
    return scores.softmax(-1) @ v.repeat_interleave(HEADS // KV_HEADS, dim=1), scores.logsumexp(-1)


class DenseFar:
    """FA3's varlen causal forward and backward over equal segments, densely."""

    @staticmethod
    def _segments(q, k, cu_seq_lens, length):
        segments = cu_seq_lens.numel() - 1
        group = q.shape[1] // k.shape[1]
        qs = q.view(segments, length, *q.shape[1:]).transpose(1, 2)
        ks = k.view(segments, length, *k.shape[1:]).transpose(1, 2).repeat_interleave(group, dim=1)
        causal = torch.ones(length, length, dtype=torch.bool).tril()
        return qs, ks, causal, group

    @staticmethod
    def forward(q, k, v, cu_seq_lens, length, scale):
        qs, ks, causal, group = DenseFar._segments(q, k, cu_seq_lens, length)
        vs = v.view(qs.shape[0], length, *v.shape[1:]).transpose(1, 2).repeat_interleave(group, dim=1)
        scores = (qs @ ks.transpose(-1, -2) * scale).masked_fill(~causal, float("-inf"))
        out = scores.softmax(-1) @ vs
        return out.transpose(1, 2).reshape(q.shape), scores.logsumexp(-1).permute(1, 0, 2).reshape(q.shape[1], -1)

    @staticmethod
    def backward(grad_out, q, k, v, out, lse, cu_seq_lens, length, scale):
        qs, ks, causal, group = DenseFar._segments(q, k, cu_seq_lens, length)
        segments = qs.shape[0]
        unpack = lambda t: t.view(segments, length, *t.shape[1:]).transpose(1, 2)  # noqa: E731
        vs = unpack(v).repeat_interleave(group, dim=1)
        dout, outs = unpack(grad_out), unpack(out)
        lses = lse.view(q.shape[1], segments, length).permute(1, 0, 2)
        scores = (qs @ ks.transpose(-1, -2) * scale).masked_fill(~causal, float("-inf"))
        probs = torch.exp(scores - lses.unsqueeze(-1))
        dscores = probs * (dout @ vs.transpose(-1, -2) - (dout * outs).sum(-1, keepdim=True))
        dq = dscores @ ks * scale
        fold = lambda t: t.view(segments, -1, group, length, t.shape[-1]).sum(2)  # noqa: E731
        dk, dv = fold(dscores.transpose(-1, -2) @ qs * scale), fold(probs.transpose(-1, -2) @ dout)
        pack = lambda t: t.transpose(1, 2).reshape(-1, *t.shape[1:2], t.shape[-1])  # noqa: E731
        return pack(dq), pack(dk), pack(dv)


def _inputs():
    generator = torch.Generator().manual_seed(0)

    def leaf(*shape):
        return torch.randn(*shape, generator=generator, dtype=torch.float64).requires_grad_()

    return (
        leaf(BATCH, HEADS, LENGTH, DIM),
        leaf(BATCH, KV_HEADS, LENGTH, DIM),
        leaf(BATCH, KV_HEADS, LENGTH, DIM),
        leaf(BATCH, HEADS, LENGTH, EXTENT),
        leaf(BATCH, HEADS, LENGTH),
    )


def _grads(out, inputs):
    weights = torch.linspace(-1.0, 1.0, out.numel(), dtype=out.dtype).view_as(out)
    return out.detach(), torch.autograd.grad((out * weights).sum(), inputs)


def test_the_split_is_the_full_attention_with_its_sink():
    inputs = _inputs()
    expected = _grads(_reference(*inputs), inputs)
    q, k, v, bias, sink = inputs
    out_band, lse_band = _band(q, k, v, bias)
    split = far_split.merge_far_attention(out_band, lse_band, q, k, v, sink, SCALE, EXTENT, far=DenseFar)
    actual = _grads(split, inputs)
    torch.testing.assert_close(actual[0], expected[0], rtol=1e-10, atol=1e-12)
    for got, want in zip(actual[1], expected[1], strict=True):
        torch.testing.assert_close(got, want, rtol=1e-9, atol=1e-11)


def test_the_split_runs_on_hopper_with_fa3_on_one_document_per_row():
    query = torch.zeros(1, HEADS, 4 * EXTENT, DIM, dtype=torch.bfloat16)
    one_document = torch.arange(4 * EXTENT).unsqueeze(0)
    assert not far_split.far_split_applies(query, EXTENT, None, one_document), "CPU keeps the band and far together"
    assert far_split._one_document_rows(one_document.expand(3, -1).clone())
    assert not far_split._one_document_rows(torch.cat([torch.arange(5), torch.arange(4 * EXTENT - 5)]).unsqueeze(0))


def test_the_attention_runs_the_band_on_flex_and_merges_the_far_keys_as_eager(monkeypatch):
    """Past two FlexAttention tiles, so no row pads; the band's mask is the window at the extent, and its output and
    normalizer take their gradients through FlexAttention's."""
    heads, kv_heads, length, dim, extent = 4, 2, 2 * kernel._TILE + 8, 16, 48
    scale = dim**-0.5
    merges = []

    def merge(*args, **kwargs):
        merges.append(args[-1])
        return far_split.merge_far_attention(*args, **kwargs, far=DenseFar)

    monkeypatch.setattr(kernel, "far_split_applies", lambda *args: True)
    monkeypatch.setattr(kernel, "merge_far_attention", merge)
    generator = torch.Generator().manual_seed(0)

    def leaf(*shape):
        return torch.randn(*shape, generator=generator).requires_grad_()

    inputs = (
        leaf(BATCH, heads, length, dim),
        leaf(BATCH, kv_heads, length, dim),
        leaf(BATCH, kv_heads, length, dim),
        leaf(BATCH, heads, length, extent),
        leaf(BATCH, heads, length, 1),
    )
    q, k, v, bias, sinks = inputs
    module = SimpleNamespace(num_key_value_groups=heads // kv_heads, training=False)
    with kernel_on_cpu(backend="eager"):
        out, _ = kernel.inkling2_relative_flex_attention(module, q, k, v, None, scale, position_bias=bias, sinks=sinks)
    assert merges == [extent], "the far keys split off"

    distance = torch.arange(length)[:, None] - torch.arange(length)[None, :]
    in_extent = (distance >= 0) & (distance < extent)
    dense_bias = bias.gather(-1, distance.clamp(0, extent - 1).expand(BATCH, heads, -1, -1))
    dense_bias = torch.where(in_extent, dense_bias, 0.0)
    causal = torch.zeros(length, length).masked_fill(distance < 0, float("-inf"))
    eager, _ = inkling2_modeling.eager_attention_forward(
        module, q, k, v, causal, scale, position_bias=dense_bias, sinks=sinks
    )
    actual, expected = _grads(out, inputs), _grads(eager, inputs)
    torch.testing.assert_close(actual[0], expected[0], rtol=1e-5, atol=1e-5)
    for got, want in zip(actual[1], expected[1], strict=True):
        torch.testing.assert_close(got, want, rtol=1e-4, atol=1e-5)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
