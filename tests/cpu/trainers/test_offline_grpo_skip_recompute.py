#!/usr/bin/env python
"""``HALO_OFFLINE_GRPO_SKIP_RECOMPUTE``: an offline GRPO micro-batch whose activations fit forwards uncheckpointed, and
its log-probs, loss and every gradient equal the checkpointed step's bit for bit under either checkpoint variant and on
the padding-free row; one that does not fit recomputes as before; every rank takes the world's answer. The bound charges
a flattened batch its real tokens and an FSDP2 rank its own gradient shard, so Muse Glimmer 30B's typical micro-batches
fit a B300 and its longest do not."""

import dataclasses
import json
import logging
import math
import os
import types
from typing import cast

import pytest
import torch
from torch.distributed.device_mesh import init_device_mesh
from transformers import MuseGlimmerConfig, MuseGlimmerForConditionalGeneration, Qwen3Config, Qwen3ForCausalLM

from halo.callbacks.gradient_checkpointing_plan import GradientCheckpointingPlanCallback
from halo.data.collators.offline_grpo import OfflineGRPODataCollatorWithPadding
from halo.distributed.fsdp import IdentityParamSet, apply_fsdp2_per_layer, mixed_precision_policy
from halo.models.gradient_checkpointing import enable_scoped_gradient_checkpointing
from halo.models.gradient_checkpointing_plan import plan_layers
from halo.trainers.grpo.objective.offline_loss import offline_loss, offline_token_objective
from halo.trainers.grpo.offline import recompute_skip
from halo.trainers.grpo.offline import trainer as offline_trainer
from halo.trainers.grpo.offline.recompute_skip import RecomputeSkipBound
from halo.trainers.grpo.offline.trainer import OfflineGRPOTrainer
from tests.common.gloo import run_gloo_ranks
from tests.common.packed_flash_varlen import set_attn_implementation
from tests.common.repo import REPO_ROOT
from tests.common.tiny_models import TINY_DENSE_FAMILIES, TINY_MOE_FAMILIES, tiny_family_model
from tests.cpu.trainers.test_offline_grpo_padding_free import FLASH, reference_flash  # noqa: F401

GIB = 2**30
# (prompt, completion) lengths per row: left-padded prompts and right-padded completions, as the collator builds them.
LENGTHS = ((5, 9), (12, 3), (2, 6), (7, 1))
ANNOUNCEMENT = "Offline GRPO: skipping activation recompute where the step fits in memory"
# torch.cuda.mem_get_info's total on a B300 (287.4 GB).
B300_BYTES = 268 * GIB
MUSE_RELEASE_CONFIG = REPO_ROOT / "tests" / "common" / "muse_glimmer_release_config.json"
# The muse-glimmer-30b-offline-grpo-fsdp2 row: 8 FSDP2 ranks, whose padding-free head peaked at 87.5 GiB allocated
# with every layer recomputing (competition/experiments/muse-offline-grpo-b300-clean-replay.json).
MUSE_RANKS = 8
MUSE_CHECKPOINTED_PEAK = int(87.5 * GIB)
# Qwen/Qwen3-4B-Instruct-2507's widths; the qwen3-4b-offline-grpo-1gpu row on one B300 peaked at 31.4 GiB checkpointed.
QWEN3_4B = {
    "hidden_size": 2560,
    "intermediate_size": 9728,
    "num_hidden_layers": 36,
    "num_attention_heads": 32,
    "num_key_value_heads": 8,
    "head_dim": 128,
    "vocab_size": 151936,
    "tie_word_embeddings": True,
}
QWEN3_4B_CHECKPOINTED_PEAK = int(31.4 * GIB)
# Its micro-batches padded to the 512-token prompt cap and the set's longest completion, 1,083 tokens, at batch 1 and 8.
QWEN3_4B_PADDED_TOKENS = {"batch_1": 512 + 1083, "batch_8": 8 * (512 + 1083)}


def _model(family: str, reentrant: bool, *, flash: bool = False):
    """Qwen3 with tied embeddings as Qwen3-4B's, so the shared weight's two gradient contributions meet in both runs."""
    torch.manual_seed(0)
    overrides = {"tie_word_embeddings": True} if family == "qwen3" else None
    model = tiny_family_model(TINY_DENSE_FAMILIES[family], overrides=overrides)
    if flash:
        set_attn_implementation(model.config, FLASH)
    enable_scoped_gradient_checkpointing(model, gradient_checkpointing_kwargs={"use_reentrant": reentrant})
    return model.train()


def _batch() -> dict[str, torch.Tensor]:
    generator = torch.Generator().manual_seed(1)
    features = []
    for row, (prompt, completion) in enumerate(LENGTHS):
        ids = torch.randint(1, 1024, (prompt + completion,), generator=generator).tolist()
        features.append(
            {
                "prompt_input_ids": ids[:prompt],
                "completion_input_ids": ids[prompt:],
                "group_id": row // 2,
                "group_size": 2,
                "advantage": (-1.0) ** row * (row + 1) / 4,
            }
        )
    return OfflineGRPODataCollatorWithPadding(pad_token_id=0)(features)


def _trainer(model, *, skips: bool, flattens: bool = False) -> OfflineGRPOTrainer:
    """The attributes the scorer and the scope read: the padded full-logits path the 6144x1 row takes, or the
    padding-free row the Muse Glimmer row takes."""
    scorer = types.SimpleNamespace(
        _scores_full_logits=True,
        _padded_rows_reason=None if flattens else "padded",
        _recompute_skip_bound=RecomputeSkipBound.of(model) if skips else None,
        _announced_recompute_skip=False,
    )
    scorer._policy_forward_scope = types.MethodType(OfflineGRPOTrainer._policy_forward_scope, scorer)
    return cast(OfflineGRPOTrainer, scorer)


def _device(monkeypatch, usable: int, total: int) -> None:
    monkeypatch.setattr(recompute_skip, "usable_device_bytes", lambda device: (usable, total))


def _replays(model) -> list[int]:
    """Per layer, how often its MLP was entered: twice where the backward recomputed the layer. On entry, as a
    non-reentrant recompute stops inside the MLP once the last saved tensor is rebuilt."""
    counts = [0] * len(plan_layers(model))
    for index, layer in enumerate(plan_layers(model)):
        layer.get_submodule("mlp").register_forward_pre_hook(lambda *_, i=index: counts.__setitem__(i, counts[i] + 1))
    return counts


def _step(trainer: OfflineGRPOTrainer, model, batch):
    """The loss forward as ``_compute_loss_inner`` runs it, the backward after the scope closed; the gradients exclude
    the Muse Glimmer composite's vision tower, which text rows never reach."""
    model.zero_grad(set_to_none=True)
    logps = OfflineGRPOTrainer._get_per_token_logps(trainer, model, *OfflineGRPOTrainer._joined_rows(batch))
    per_token_loss, _ = offline_token_objective(
        logps, logps, batch["advantage"], policy_gradient_formulation="reinforce"
    )
    loss = offline_loss(
        per_token_loss,
        batch["completion_attention_mask"],
        batch["group_size"],
        loss_type="dapo",
        max_completion_length=None,
    )
    loss.backward()
    gradients = {name: p.grad.clone() for name, p in model.named_parameters() if p.grad is not None}
    return logps.detach(), loss.detach(), gradients


STEPS = {
    "qwen3_non_reentrant": ("qwen3", False, False),
    "qwen3_reentrant": ("qwen3", True, False),
    "muse_glimmer_non_reentrant": ("muse_glimmer", False, False),
    "muse_glimmer_non_reentrant_padding_free": ("muse_glimmer", False, True),
}


@pytest.mark.usefixtures("reference_flash")
@pytest.mark.parametrize(("family", "reentrant", "flattens"), list(STEPS.values()), ids=list(STEPS))
def test_a_step_that_fits_skips_the_recompute_and_trains_bitwise_as_the_checkpointed_one(
    monkeypatch, caplog, family, reentrant, flattens
):
    _device(monkeypatch, usable=GIB, total=GIB)
    batch = _batch()
    stock_model, skipping_model = _model(family, reentrant, flash=flattens), _model(family, reentrant, flash=flattens)
    stock_replays, skipping_replays = _replays(stock_model), _replays(skipping_model)

    stock = _step(_trainer(stock_model, skips=False, flattens=flattens), stock_model, batch)
    trainer = _trainer(skipping_model, skips=True, flattens=flattens)
    with caplog.at_level(logging.INFO, logger="halo.trainers.grpo.offline.trainer"):
        skipped = _step(trainer, skipping_model, batch)
        replays_of_one_step = list(skipping_replays)
        _step(trainer, skipping_model, batch)

    assert stock_replays == [2] * len(stock_replays), "the premise: the stock step recomputes every layer"
    assert replays_of_one_step == [1] * len(skipping_replays), "a fitting step recomputed a layer"
    assert all(layer.gradient_checkpointing for layer in plan_layers(skipping_model)), "a flag was not restored"
    assert [r.getMessage() for r in caplog.records].count(ANNOUNCEMENT) == 1
    assert torch.equal(skipped[0], stock[0]), "log-probs moved"
    assert torch.equal(skipped[1], stock[1]), "the loss moved"
    assert stock[2].keys() == skipped[2].keys()
    for name, grad in stock[2].items():
        assert torch.equal(skipped[2][name], grad), f"{name}'s gradient moved"


@pytest.mark.usefixtures("reference_flash")
@pytest.mark.parametrize(("flattens", "charged"), [(True, "real"), (False, "padded")], ids=["flattened", "padded"])
def test_the_bound_charges_a_flattened_batch_its_real_tokens(monkeypatch, flattens, charged):
    """The flattened forward runs only the rows' real tokens, whose spans it already holds on the host."""
    _device(monkeypatch, usable=GIB, total=GIB)
    charged_tokens = []
    agree = offline_trainer.layers_skipping_recompute
    monkeypatch.setattr(
        offline_trainer,
        "layers_skipping_recompute",
        lambda bound, tokens: charged_tokens.append(tokens) or agree(bound, tokens),
    )
    model = _model("muse_glimmer", reentrant=False, flash=True)
    batch = _batch()
    _step(_trainer(model, skips=True, flattens=flattens), model, batch)
    input_ids, attention_mask, _ = OfflineGRPOTrainer._joined_rows(batch)
    expected = {"real": int(attention_mask.sum()), "padded": input_ids.numel()}[charged]
    assert sum(sum(LENGTHS, ())) < input_ids.numel(), "the premise: the batch is padded"
    assert charged_tokens == [expected]


@pytest.mark.parametrize(
    ("usable", "total"),
    [(0, GIB), (GIB, 8 * GIB)],
    ids=["device_full", "inside_the_headroom"],
)
def test_a_step_that_does_not_fit_recomputes(monkeypatch, caplog, usable, total):
    """A gibibyte free holds the tiny step many times over, but not past the 15% of an 8 GiB device kept free."""
    _device(monkeypatch, usable=usable, total=total)
    model = _model("muse_glimmer", reentrant=False)
    replays = _replays(model)
    with caplog.at_level(logging.INFO, logger="halo.trainers.grpo.offline.trainer"):
        _step(_trainer(model, skips=True), model, _batch())
    assert replays == [2] * len(replays)
    assert ANNOUNCEMENT not in [r.getMessage() for r in caplog.records]


def test_off_the_device_nothing_is_skipped():
    """The CPU tier's model has no device memory to read, so it keeps its recompute."""
    bound = RecomputeSkipBound.of(_model("muse_glimmer", reentrant=False))
    assert bound is not None
    assert recompute_skip.layers_skipping_recompute(bound, 64) == []


def _meta_bf16(config_class, model_class, config: dict):
    with torch.device("meta"):
        model = model_class(config_class(**config)).to(torch.bfloat16)
    enable_scoped_gradient_checkpointing(model, gradient_checkpointing_kwargs={"use_reentrant": False})
    return model


def _fsdp2_shards(bound: RecomputeSkipBound, ranks: int) -> RecomputeSkipBound:
    """``bound`` as FSDP2 rank 0 of ``ranks`` holds it: every parameter gathered whole in the forward, and each gradient
    its dim-0 shard, rank 0's being the largest."""
    return dataclasses.replace(
        bound,
        gathered_bytes=sum(p.numel() * p.element_size() for p, _ in bound.gradient_bytes),
        gradient_bytes=tuple(
            (p, math.ceil(p.size(0) / ranks) * (p.numel() // p.size(0)) * p.element_size())
            for p, _ in bound.gradient_bytes
        ),
    )


def _muse_release_bound() -> RecomputeSkipBound:
    config = json.loads(MUSE_RELEASE_CONFIG.read_text())
    model = _meta_bf16(MuseGlimmerConfig, MuseGlimmerForConditionalGeneration, config)
    bound = RecomputeSkipBound.of(model)
    assert bound is not None
    return _fsdp2_shards(bound, MUSE_RANKS)


@pytest.mark.parametrize(("tokens", "fits"), [(4600, True), (5000, True), (5500, True), (8000, False)])
def test_muse_glimmer_30b_skips_its_typical_micro_batches_and_recomputes_its_longest(tokens, fits):
    """The release's 52 layers keep 33.8 hidden states each, 22.3 MiB per token, charged 1.1x. On the step's 87.5 GiB
    checkpointed footprint (the gathered weights and gradient shards the bound charges itself, and what the forward
    finds allocated), a 268 GiB device fits about 5,850 real tokens past its 15% headroom."""
    bound = _muse_release_bound()
    assert bound.activation_bytes_per_token == math.ceil(225280 * 52 * 2 * 1.1)
    assert 55 * GIB < bound.gathered_bytes < 56 * GIB, "the premise: 29.78B bf16 parameters"
    assert 6.9 * GIB < bound.bytes_needed(0) - bound.gathered_bytes < 7 * GIB, "the premise: an eighth of them"
    in_use = MUSE_CHECKPOINTED_PEAK - bound.bytes_needed(0)
    assert recompute_skip.fits_device(bound.bytes_needed(tokens), B300_BYTES - in_use, B300_BYTES) is fits


def test_muse_glimmer_30b_charged_its_whole_gradients_per_rank_fits_less():
    """Charging each rank the whole model's gradients, as a global DTensor count would, takes 48.5 GiB more."""
    sharded = _muse_release_bound()
    whole = dataclasses.replace(sharded, gradient_bytes=tuple((p, p.numel() * 2) for p, _ in sharded.gradient_bytes))
    assert whole.bytes_needed(0) - sharded.bytes_needed(0) > 48 * GIB
    in_use = MUSE_CHECKPOINTED_PEAK - sharded.bytes_needed(0)
    assert recompute_skip.fits_device(sharded.bytes_needed(5000), B300_BYTES - in_use, B300_BYTES)
    assert not recompute_skip.fits_device(whole.bytes_needed(5000), B300_BYTES - in_use, B300_BYTES)


@pytest.mark.parametrize("tokens", list(QWEN3_4B_PADDED_TOKENS.values()), ids=list(QWEN3_4B_PADDED_TOKENS))
def test_qwen3_4b_still_skips_at_both_points_of_its_row(tokens):
    """One B300, no FSDP2: the widths' charge is 8.6 MiB per token (the earlier fixed 48 hidden states: 8.4), and the
    longest padded batch fits with the whole checkpointed peak counted as in use."""
    bound = RecomputeSkipBound.of(_meta_bf16(Qwen3Config, Qwen3ForCausalLM, QWEN3_4B))
    assert bound is not None and bound.gathered_bytes == 0
    assert bound.activation_bytes_per_token == math.ceil((18 * 2560 + 6 * 4096 + 4 * 1024 + 4 * 9728) * 36 * 2 * 1.1)
    assert recompute_skip.fits_device(bound.bytes_needed(tokens), B300_BYTES - QWEN3_4B_CHECKPOINTED_PEAK, B300_BYTES)


def _resolver(model, callbacks) -> OfflineGRPOTrainer:
    return cast(
        OfflineGRPOTrainer,
        types.SimpleNamespace(
            accelerator=types.SimpleNamespace(unwrap_model=lambda wrapped: wrapped),
            model=model,
            args=types.SimpleNamespace(gradient_checkpointing=True),
            _pp_runner=None,
            callback_handler=types.SimpleNamespace(callbacks=callbacks),
        ),
    )


def test_the_switch_keeps_routed_experts_recomputing_and_refuses_the_checkpointing_plan(monkeypatch):
    monkeypatch.setenv("HALO_OFFLINE_GRPO_SKIP_RECOMPUTE", "1")
    dense = tiny_family_model(TINY_DENSE_FAMILIES["qwen3"])
    composite = tiny_family_model(TINY_DENSE_FAMILIES["muse_glimmer"])
    moe = tiny_family_model(TINY_MOE_FAMILIES["qwen3_moe"])
    for model in (dense, composite, moe):
        set_attn_implementation(model.config, FLASH)
    assert OfflineGRPOTrainer._resolve_recompute_skip(_resolver(dense, [])) is not None
    assert OfflineGRPOTrainer._resolve_recompute_skip(_resolver(composite, [])) is not None
    assert OfflineGRPOTrainer._resolve_recompute_skip(_resolver(moe, [])) is None
    plan = object.__new__(GradientCheckpointingPlanCallback)
    with pytest.raises(ValueError, match="gradient_checkpointing_plan: off"):
        OfflineGRPOTrainer._resolve_recompute_skip(_resolver(dense, [plan]))


def _fsdp2_worker(rank: int, out_dir: str):
    model = _model("muse_glimmer", reentrant=False)
    whole = sum(p.numel() * p.element_size() for p in model.parameters() if p.requires_grad)
    policy = mixed_precision_policy(torch.float32, fp32_reduce=True, cast_forward_inputs=True)
    apply_fsdp2_per_layer(model, init_device_mesh("cpu", (2,)), policy, False, IdentityParamSet())
    bound = RecomputeSkipBound.of(model)
    assert bound is not None
    with open(os.path.join(out_dir, f"rank{rank}.json"), "w") as f:
        json.dump({"whole": whole, "gathered": bound.gathered_bytes, "gradients": bound.bytes_needed(0)}, f)


def test_an_fsdp2_rank_charges_its_own_gradient_shard_and_the_whole_gathered_weights(tmp_path):
    """The ranks' gradient charges add up to the model's gradients once, where a DTensor's global size would charge
    each rank all of them; each rank gathers every weight in the forward."""
    run_gloo_ranks(_fsdp2_worker, 2, str(tmp_path))
    ranks = [json.loads((tmp_path / f"rank{r}.json").read_text()) for r in range(2)]
    whole = ranks[0]["whole"]
    assert [r["gathered"] for r in ranks] == [whole, whole]
    assert sum(r["gradients"] - r["gathered"] for r in ranks) == whole


@pytest.mark.parametrize("attention", ["eager", "sdpa"])
def test_the_switch_keeps_non_flash_attention_recomputing(monkeypatch, attention):
    """The bound counts flash attention's activations: eager and SDPA attention may keep ``[S, S]`` scores outside it."""
    monkeypatch.setenv("HALO_OFFLINE_GRPO_SKIP_RECOMPUTE", "1")
    dense = tiny_family_model(TINY_DENSE_FAMILIES["qwen3"])
    set_attn_implementation(dense.config, attention)
    assert OfflineGRPOTrainer._resolve_recompute_skip(_resolver(dense, [])) is None


def _agreement_worker(rank: int, out_dir: str, fitting_ranks: list[int]):
    usable = GIB if rank in fitting_ranks else 0
    recompute_skip.usable_device_bytes = lambda device: (usable, GIB)
    bound = RecomputeSkipBound.of(_model("qwen3", reentrant=False))
    assert bound is not None
    layers = recompute_skip.layers_skipping_recompute(bound, 64)
    with open(os.path.join(out_dir, f"rank{rank}.json"), "w") as f:
        json.dump(len(layers), f)


@pytest.mark.parametrize(("fitting_ranks", "skipped"), [([0], 0), ([0, 1], 8)], ids=["one_rank_fits", "both_fit"])
def test_every_rank_takes_the_worlds_answer(tmp_path, fitting_ranks, skipped):
    """A rank skipping where its peer recomputes would run a layer's collectives its peer never joins."""
    run_gloo_ranks(_agreement_worker, 2, str(tmp_path), fitting_ranks)
    assert [json.loads((tmp_path / f"rank{r}.json").read_text()) for r in range(2)] == [skipped, skipped]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
