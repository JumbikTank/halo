"""GPT-OSS Reward padding reuse: one padded row's expert output stands in for every identical padded row, the router
load the bias balancer reads still counts every padded row, and the trainer enables the path only where its padded rows
are identical.

The layer runs as rank 0 of the harness's two-rank EP layout, with a transport that hands rank 0 its own experts' slots
and DeepEP's ``-1`` for the rest, so expert compute sees the receive the measured ep8 row's DeepEP hands it."""

import weakref
from types import SimpleNamespace
from unittest import mock

import pytest
import torch
from torch import nn
from transformers.models.gpt_oss.configuration_gpt_oss import GptOssConfig
from trl import RewardTrainer
from trl.trainer.reward_trainer import DataCollatorForPreference

from halo.distributed.expert_parallel.deepep import dispatcher as ep_dispatcher
from halo.distributed.expert_parallel.deepep.dispatcher import DeepEPDispatcher
from halo.distributed.expert_parallel.families.gpt_oss import gpt_oss_reward_padding
from halo.trainers.reward import bradley_terry
from halo.trainers.reward.bradley_terry import DistributedRewardTrainer
from tests.common.ep_stubs import LoopbackBackend
from tests.common.grouped_gemm_layers import GEMM_FAMILIES, gemm_layer

_PAD_ID = 7
# Right padding of different lengths, and one unpadded row.
_MASK = torch.tensor([[1, 1, 1, 1, 1, 0, 0, 0], [1, 1, 1, 1, 1, 1, 1, 1], [1, 1, 0, 0, 0, 0, 0, 0]])


class _RankZeroBackend(LoopbackBackend):
    """DeepEP's receive on rank 0: its own experts' slots as local ids, every other slot ``-1``. The other rank's
    experts contribute nothing, alike on both paths compared."""

    def dispatch_forward(self, x, topk_idx, topk_weights):
        local = self._d.num_experts // self._d.ep_size
        recv_idx = topk_idx.masked_fill(topk_idx >= local, -1)
        counts = tuple(torch.bincount(recv_idx[recv_idx >= 0], minlength=local).tolist())
        return x.clone(), recv_idx, topk_weights.clone(), "handle", counts

    def destroy(self, *, free_buffer: bool = True) -> None:
        pass


@pytest.fixture(autouse=True)
def rank_zero_transport(monkeypatch):
    """DeepEP's index dtype without the native extension."""
    monkeypatch.setattr(ep_dispatcher, "deep_ep", lambda: SimpleNamespace(topk_idx_t=torch.int64))
    monkeypatch.setattr(ep_dispatcher, "_live_dispatchers", weakref.WeakValueDictionary())


def _balanced_layer():
    layer = gemm_layer("gpt_oss", "ep2", "defaults")
    # The harness leaves dispatch unwired; this one carries the transport above in place of DeepEP's buffer.
    dispatcher = object.__new__(DeepEPDispatcher)
    dispatcher.__dict__.update(
        ep_config=layer.ep_config,
        num_experts=layer.num_experts,
        hidden_dim=layer.hidden_dim,
        ep_size=layer.ep_size,
        _noop=False,
        _live=False,
    )
    dispatcher.backend = _RankZeroBackend(dispatcher, [])
    layer.dispatcher = dispatcher
    layer.enable_bias_balancing()
    with torch.no_grad():
        # A nonzero bias, so selection runs through the adopted native slot as after balancing steps; it leans toward
        # rank 0's experts, so suppressed padded slots would have reached this rank's compute.
        layer.balancing_biases.copy_(torch.linspace(0.5, -0.5, layer.num_experts))
    return layer.train()


def _hidden_states(hidden: int) -> torch.Tensor:
    """Identical hidden states at every pad, as FA4's zeroed masked-query output leaves them at every layer."""
    torch.manual_seed(1)
    states = torch.randn(*_MASK.shape, hidden, dtype=torch.bfloat16)
    states[~_MASK.bool()] = torch.randn(hidden, dtype=torch.bfloat16)
    return states


def _forward(layer, states, *, padding: bool):
    layer.expert_load_counter = None
    with gpt_oss_reward_padding(_MASK) if padding else torch.enable_grad():
        out, logits = layer(states.clone())
    load = layer.expert_load_counter
    assert load is not None, "premise: a training forward records its expert load"
    return out, logits, load.clone()


def test_padding_reuse_matches_the_stock_layer_and_its_expert_load():
    layer = _balanced_layer()
    states = _hidden_states(layer.hidden_dim)
    stock_out, stock_logits, stock_load = _forward(layer, states, padding=False)
    out, logits, load = _forward(layer, states, padding=True)

    padded = ~_MASK.bool()
    assert torch.equal(out[padded], stock_out[padded]), "a padded row differs from the stock layer's"
    assert torch.equal(out[~padded], stock_out[~padded]), "an attended row differs from the stock layer's"
    assert torch.equal(logits, stock_logits)
    assert torch.equal(load, stock_load), "padded rows must still count toward the native bias balancing"
    assert load.sum().item() == _MASK.numel() * layer.top_k


def test_padding_reuse_refuses_a_batch_it_does_not_describe():
    layer = _balanced_layer()
    states = _hidden_states(layer.hidden_dim)
    with gpt_oss_reward_padding(_MASK[:2]), pytest.raises(RuntimeError, match="full row-major batch"):
        layer(states)


class _RewardModel(nn.Module):
    """The trainer's model as its gate reads it: a GPT-OSS config over one balanced EP layer."""

    def __init__(self, config: GptOssConfig, *, gradient_checkpointing: bool):
        super().__init__()
        self.layer = _balanced_layer()
        self.config = config
        self.is_gradient_checkpointing = gradient_checkpointing


def _gate(*, pad_id=_PAD_ID, vlm=False, checkpointing=False, model_checkpointing=False) -> bool:
    """The trainer's gate on a model holding one balanced GPT-OSS EP layer, past the base constructors."""
    config = GptOssConfig.from_dict({**GEMM_FAMILIES["gpt_oss"][3], "pad_token_id": _PAD_ID})
    # The measured row's attention in place of the harness's eager one.
    config._attn_implementation = "flash_attention_4"
    model = _RewardModel(config, gradient_checkpointing=model_checkpointing)
    tokenizer = object()

    def base_init(self, *args, **kwargs):
        self.args = SimpleNamespace(gradient_checkpointing=checkpointing, bf16=True)
        self.model = model
        self.data_collator = kwargs["data_collator"]

    def configure(self):
        self.parallelism_config = SimpleNamespace(
            ep_size=8,
            use_grouped_gemm=True,
            lowp=SimpleNamespace(enabled=False),
            is_tp_mode=False,
            is_expert_tp_mode=False,
            is_cp_mode=False,
            is_pp_mode=False,
        )

    with (
        mock.patch.object(RewardTrainer, "__init__", base_init),
        mock.patch.object(DistributedRewardTrainer, "_init_distributed_config", lambda self, kwargs, **_: kwargs),
        mock.patch.object(DistributedRewardTrainer, "_configure_distributed_modes", configure),
        mock.patch.object(bradley_terry, "resolve_tokenizer", lambda pc: tokenizer if vlm else pc),
    ):
        trainer = DistributedRewardTrainer(
            processing_class=object() if vlm else tokenizer,
            data_collator=DataCollatorForPreference(pad_token_id=pad_id),
        )
    return trainer._compact_gpt_oss_padding


def test_the_trainer_gate_enables_only_identical_padding():
    assert _gate(), "premise: the measured text Reward configuration enables the path"
    assert not _gate(pad_id=_PAD_ID + 1), "a collator pad id the model does not embed as its pad"
    assert not _gate(vlm=True), "a VLM batch"
    assert not _gate(checkpointing=True), "gradient checkpointing requested in the arguments"
    assert not _gate(model_checkpointing=True), "gradient checkpointing already on the model"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
