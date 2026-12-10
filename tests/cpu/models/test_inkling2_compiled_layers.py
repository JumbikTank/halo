"""Inkling 2's compiled decoder layers: on a tiny Inkling-2-Mini with attention LoRA, its EP layers at one rank and
reentrant checkpointing, a compiled step (``aot_eager`` here, Inductor on CUDA) gives the eager step's loss and every
adapter gradient, on one document and on a packed row whose convolution taps stop at a document start. Each layer
class compiles its own forward, not transformers' wrappers every class shares, under a recompile limit of its own. The
experts and the attention kernel stay outside the graphs, the short convolution's traced form is the extension's, and
the switch and a cached call keep the eager layers."""

import pytest
import torch
import torch._dynamo
from torch._dynamo.utils import counters
from transformers.models.inkling2_loop.modeling_inkling2_loop import causal_conv1d_fn

import halo.models.families.inkling2 as inkling2
from halo.distributed.expert_parallel.families.inkling2 import EPInkling2MoELayer
from tests.common.inkling2 import TINY_INKLING2_LOOP_TEXT
from tests.cpu.models.inkling2_mini import tiny_mini_with_lora, train_step

VOCAB = TINY_INKLING2_LOOP_TEXT["unpadded_vocab_size"]


@pytest.fixture(autouse=True)
def _fresh_dynamo():
    inkling2.apply_inkling2_patches()
    torch._dynamo.reset()
    counters.clear()
    inkling2._compiled_forwards.clear()
    yield
    torch._dynamo.reset()
    inkling2._compiled_forwards.clear()


def _compiled_on_cpu(monkeypatch):
    monkeypatch.setattr(inkling2, "COMPILED_LAYER_DEVICES", ("cpu",))
    monkeypatch.setattr(inkling2, "COMPILE_BACKEND", "aot_eager")


def _inputs(packed: bool) -> dict:
    ids = torch.randint(0, VOCAB, (1 if packed else 2, 40), generator=torch.Generator().manual_seed(1))
    inputs = {"input_ids": ids, "labels": ids}
    if packed:
        # Two documents in one row: every short convolution drops the taps that reach across the start at 17.
        inputs["position_ids"] = torch.cat([torch.arange(17), torch.arange(23)]).unsqueeze(0)
    return inputs


@pytest.mark.parametrize("packed", [False, True])
def test_a_compiled_step_is_the_eager_step(monkeypatch, packed):
    inputs = _inputs(packed)
    eager_loss, eager_grads = train_step(tiny_mini_with_lora(), **inputs)
    assert counters["stats"]["unique_graphs"] == 0

    _compiled_on_cpu(monkeypatch)
    recompile_limit = torch._dynamo.config.recompile_limit
    loss, grads = train_step(tiny_mini_with_lora(), **inputs)
    assert counters["stats"]["unique_graphs"] > 0
    assert set(grads) == set(eager_grads) and len(grads) > 0
    torch.testing.assert_close(loss, eager_loss, rtol=1e-5, atol=1e-6)
    for name, grad in grads.items():
        torch.testing.assert_close(grad, eager_grads[name], rtol=1e-4, atol=1e-6, msg=name)
    # The experts run eager between the graphs, never traced into them.
    breaks = " ".join(counters["graph_break"])
    assert EPInkling2MoELayer.forward.__qualname__ in breaks
    layer_forwards = [forward for forward in inkling2._compiled_forwards if "DecoderLayer" in forward.__qualname__]
    assert layer_forwards and not any(hasattr(forward, "__wrapped__") for forward in layer_forwards)
    assert torch._dynamo.config.recompile_limit == recompile_limit, "the process-wide limit is left alone"


def test_the_traced_convolution_is_the_extension_reference():
    generator = torch.Generator().manual_seed(3)
    context = torch.randn(2, 6, 11, generator=generator)
    weight = torch.randn(6, 4, generator=generator)
    bias = torch.randn(6, generator=generator)
    for b in (None, bias):
        torch.testing.assert_close(inkling2._causal_conv1d(context, weight, b), causal_conv1d_fn(context, weight, b))


def test_the_switch_and_a_cached_call_keep_the_eager_layers(monkeypatch):
    _compiled_on_cpu(monkeypatch)
    monkeypatch.setenv(inkling2.COMPILED_LAYERS_ENV, "0")
    train_step(tiny_mini_with_lora(), **_inputs(packed=False))
    assert counters["stats"]["unique_graphs"] == 0

    monkeypatch.delenv(inkling2.COMPILED_LAYERS_ENV)
    model = tiny_mini_with_lora().eval()
    with torch.no_grad():
        model.generate(input_ids=_inputs(packed=False)["input_ids"][:1, :8], max_new_tokens=2, do_sample=False)
    # The message read and the expert activation take no cache and may compile; no decoder layer call did.
    compiled = [forward.__qualname__ for forward in inkling2._compiled_forwards]
    assert compiled and not any("DecoderLayer" in name for name in compiled)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
