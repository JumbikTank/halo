#!/usr/bin/env python
"""``HALO_OFFLINE_GRPO_SKIP_RECOMPUTE``: an offline GRPO micro-batch whose activations fit forwards uncheckpointed, and
its log-probs, loss and every gradient equal the checkpointed step's bit for bit under either checkpoint variant; one
that does not fit recomputes as before; every rank takes the world's answer."""

import json
import logging
import os
import types
from typing import cast

import pytest
import torch

from halo.callbacks.gradient_checkpointing_plan import GradientCheckpointingPlanCallback
from halo.data.collators.offline_grpo import OfflineGRPODataCollatorWithPadding
from halo.models.gradient_checkpointing import enable_scoped_gradient_checkpointing
from halo.models.gradient_checkpointing_plan import plan_layers
from halo.trainers.grpo.objective.offline_loss import offline_loss, offline_token_objective
from halo.trainers.grpo.offline import recompute_skip
from halo.trainers.grpo.offline import trainer as trainer_module
from halo.trainers.grpo.offline.trainer import OfflineGRPOTrainer
from tests.common.gloo import run_gloo_ranks
from tests.common.packed_flash_varlen import set_attn_implementation
from tests.common.tiny_models import TINY_DENSE_FAMILIES, TINY_MOE_FAMILIES, tiny_family_model

GIB = 2**30
# (prompt, completion) lengths per row: left-padded prompts and right-padded completions, as the collator builds them.
LENGTHS = ((5, 9), (12, 3), (2, 6), (7, 1))
ANNOUNCEMENT = "Offline GRPO: skipping activation recompute where the step fits in memory"


def _model(reentrant: bool):
    """Tied embeddings as Qwen3-4B's, so the shared weight's two gradient contributions meet in both runs."""
    torch.manual_seed(0)
    model = tiny_family_model(TINY_DENSE_FAMILIES["qwen3"], overrides={"tie_word_embeddings": True})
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


def _trainer(skips: bool, padded_rows_reason: str | None = "padded") -> OfflineGRPOTrainer:
    """The attributes the scorer and the scope read, on the padded full-logits path the 6144x1 row takes unless
    ``padded_rows_reason`` is None."""
    scorer = types.SimpleNamespace(
        _scores_full_logits=True,
        _padded_rows_reason=padded_rows_reason,
        _skips_recompute=skips,
        _announced_recompute_skip=False,
        _packed_layers=None,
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
    """The loss forward as ``_compute_loss_inner`` runs it, the scorer scoping its own forward."""
    model.zero_grad(set_to_none=True)
    input_ids, attention_mask, logits_to_keep = OfflineGRPOTrainer._joined_rows(batch)
    logps = OfflineGRPOTrainer._get_per_token_logps(trainer, model, input_ids, attention_mask, logits_to_keep)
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
    return logps.detach(), loss.detach(), {name: p.grad.clone() for name, p in model.named_parameters()}


@pytest.mark.parametrize("reentrant", [False, True], ids=["non_reentrant", "reentrant"])
def test_a_step_that_fits_skips_the_recompute_and_trains_bitwise_as_the_checkpointed_one(
    monkeypatch, caplog, reentrant
):
    _device(monkeypatch, usable=GIB, total=GIB)
    batch = _batch()
    stock_model, skipping_model = _model(reentrant), _model(reentrant)
    stock_replays, skipping_replays = _replays(stock_model), _replays(skipping_model)

    stock = _step(_trainer(skips=False), stock_model, batch)
    trainer = _trainer(skips=True)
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


@pytest.mark.parametrize(
    ("usable", "total"),
    [(0, GIB), (GIB, 8 * GIB)],
    ids=["device_full", "inside_the_headroom"],
)
def test_a_step_that_does_not_fit_recomputes(monkeypatch, caplog, usable, total):
    """A gibibyte free holds the tiny step many times over, but not past the 15% of an 8 GiB device kept free."""
    _device(monkeypatch, usable=usable, total=total)
    model = _model(reentrant=False)
    replays = _replays(model)
    with caplog.at_level(logging.INFO, logger="halo.trainers.grpo.offline.trainer"):
        _step(_trainer(skips=True), model, _batch())
    assert replays == [2] * len(replays)
    assert ANNOUNCEMENT not in [r.getMessage() for r in caplog.records]


def test_off_the_device_nothing_is_skipped():
    """The CPU tier's model has no device memory to read, so it keeps its recompute."""
    model = _model(reentrant=False)
    assert recompute_skip.layers_skipping_recompute(model, 64) == []


def test_the_flattened_forward_is_sized_by_its_real_tokens(monkeypatch):
    """Where the rows flatten, the forward runs the batch's real tokens alone; sizing it by the padded batch would
    recompute steps that fit."""
    sized: list[int] = []
    monkeypatch.setattr(trainer_module, "layers_skipping_recompute", lambda model, tokens: sized.append(tokens) or [])
    monkeypatch.setattr(trainer_module, "padding_free_completion_logps", lambda *args: torch.zeros(1))
    model = _model(reentrant=False)
    input_ids, attention_mask, logits_to_keep = OfflineGRPOTrainer._joined_rows(_batch())
    trainer = _trainer(skips=True, padded_rows_reason=None)
    OfflineGRPOTrainer._get_per_token_logps(trainer, model, input_ids, attention_mask, logits_to_keep)
    assert sized == [sum(prompt + completion for prompt, completion in LENGTHS)] != [input_ids.numel()]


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
    moe = tiny_family_model(TINY_MOE_FAMILIES["qwen3_moe"])
    for model in (dense, moe):
        set_attn_implementation(model.config, "flash_attention_2")
    assert OfflineGRPOTrainer._resolve_recompute_skip(_resolver(dense, []))
    assert not OfflineGRPOTrainer._resolve_recompute_skip(_resolver(moe, []))
    plan = object.__new__(GradientCheckpointingPlanCallback)
    with pytest.raises(ValueError, match="gradient_checkpointing_plan: off"):
        OfflineGRPOTrainer._resolve_recompute_skip(_resolver(dense, [plan]))


@pytest.mark.parametrize("attention", ["eager", "sdpa"])
def test_the_switch_keeps_non_flash_attention_recomputing(monkeypatch, attention):
    """The bound is a flash measurement: eager and SDPA attention may keep ``[S, S]`` scores outside it."""
    monkeypatch.setenv("HALO_OFFLINE_GRPO_SKIP_RECOMPUTE", "1")
    dense = tiny_family_model(TINY_DENSE_FAMILIES["qwen3"])
    set_attn_implementation(dense.config, attention)
    assert not OfflineGRPOTrainer._resolve_recompute_skip(_resolver(dense, []))


def _agreement_worker(rank: int, out_dir: str, fitting_ranks: list[int]):
    usable = GIB if rank in fitting_ranks else 0
    recompute_skip.usable_device_bytes = lambda device: (usable, GIB)
    layers = recompute_skip.layers_skipping_recompute(_model(reentrant=False), 64)
    with open(os.path.join(out_dir, f"rank{rank}.json"), "w") as f:
        json.dump(len(layers), f)


@pytest.mark.parametrize(("fitting_ranks", "skipped"), [([0], 0), ([0, 1], 8)], ids=["one_rank_fits", "both_fit"])
def test_every_rank_takes_the_worlds_answer(tmp_path, fitting_ranks, skipped):
    """A rank skipping where its peer recomputes would run a layer's collectives its peer never joins."""
    run_gloo_ranks(_agreement_worker, 2, str(tmp_path), fitting_ranks)
    assert [json.loads((tmp_path / f"rank{r}.json").read_text()) for r in range(2)] == [skipped, skipped]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
