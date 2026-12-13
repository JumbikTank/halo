"""Every trainer family freezes what is alive when training begins out of Python's cyclic garbage collector, so a
full collection mid-step does not walk the model, data and trainer, and unfreezes it when training ends;
``HALO_GC_COLLECT_INTERVAL`` also hands the young generations' collections to every Nth step end."""

import gc
from types import SimpleNamespace

import pytest
import torch
from datasets import Dataset
from transformers import Qwen3Config, Qwen3ForCausalLM, Qwen3ForSequenceClassification, TrainerCallback
from trl import DPOConfig, RewardConfig, SFTConfig

from halo.callbacks.gc_freeze import GCFreezeCallback
from halo.configs.preference import SMPOConfig
from halo.distributed.parallelism_config import ParallelismConfig
from halo.trainers.grpo.offline.trainer import OfflineGRPOTrainer
from halo.trainers.preference.dpo import DistributedDPOTrainer
from halo.trainers.preference.smpo import SMPOTrainer
from halo.trainers.reward.bradley_terry import DistributedRewardTrainer
from halo.trainers.sft import DistributedSFTTrainer
from tests.common.offline_grpo import (
    OFFLINE_VOCAB,
    make_offline_tokenizer,
    offline_grpo_config,
    offline_grpo_dataset,
)


def _config(**extra) -> Qwen3Config:
    return Qwen3Config(
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        vocab_size=len(OFFLINE_VOCAB),
        pad_token_id=OFFLINE_VOCAB["<pad>"],
        eos_token_id=OFFLINE_VOCAB["<eos>"],
        **extra,
    )


def _policy() -> Qwen3ForCausalLM:
    torch.manual_seed(0)
    return Qwen3ForCausalLM(_config())


_PLAIN_RUN = {"use_cpu": True, "bf16": False, "report_to": "none", "save_strategy": "no", "disable_tqdm": True}


def _sft(tmp_path, callbacks=(), max_steps=2):
    vocab = len(OFFLINE_VOCAB)
    rows = [[3 + (i + j) % (vocab - 3) for j in range(8)] for i in range(4)]
    args = SFTConfig(
        output_dir=str(tmp_path),
        max_length=8,
        per_device_train_batch_size=2,
        max_steps=max_steps,
        gradient_checkpointing=False,
        use_liger_kernel=False,
        dataloader_num_workers=0,
        **_PLAIN_RUN,
    )
    return DistributedSFTTrainer(
        model=_policy(),
        args=args,
        train_dataset=Dataset.from_dict({"input_ids": rows}),
        processing_class=make_offline_tokenizer(),
        parallelism_config=ParallelismConfig(),
        callbacks=list(callbacks),
    )


def _dpo(tmp_path):
    rows = [{"prompt": "question alpha answer", "chosen": " yes alpha", "rejected": " no bravo maybe"}] * 4
    return DistributedDPOTrainer(
        model=_policy(),
        ref_model=_policy(),
        args=DPOConfig(output_dir=str(tmp_path), dataset_num_proc=1, max_length=16, **_PLAIN_RUN),
        train_dataset=Dataset.from_list(rows),
        processing_class=make_offline_tokenizer(),
        parallelism_config=ParallelismConfig(),
    )


def _smpo(tmp_path):
    return SMPOTrainer(
        model=_policy(),
        args=SMPOConfig(output_dir=str(tmp_path), **_PLAIN_RUN),
        processing_class=SimpleNamespace(pad_token_id=OFFLINE_VOCAB["<pad>"], eos_token_id=OFFLINE_VOCAB["<eos>"]),
        parallelism_config=ParallelismConfig(),
        is_vlm=False,
    )


def _reward(tmp_path):
    torch.manual_seed(0)
    rows = [{"chosen": "question alpha yes", "rejected": "question alpha no"}] * 4
    return DistributedRewardTrainer(
        model=Qwen3ForSequenceClassification(_config(num_labels=1)),
        args=RewardConfig(output_dir=str(tmp_path), dataset_num_proc=1, max_length=16, **_PLAIN_RUN),
        train_dataset=Dataset.from_list(rows),
        processing_class=make_offline_tokenizer(),
        parallelism_config=ParallelismConfig(),
    )


def _offline_grpo(tmp_path):
    args = offline_grpo_config(
        str(tmp_path),
        steps=2,
        save_steps=2,
        seed=0,
        kl_beta=0.0,
        evaluate=False,
        save=False,
        gradient_checkpointing=False,
        use_chunked_grpo_logprobs=False,
        use_cpu=True,
        bf16=False,
    )
    return OfflineGRPOTrainer(
        model=_policy(),
        args=args,
        train_dataset=offline_grpo_dataset(4),
        processing_class=make_offline_tokenizer(),
        parallelism_config=ParallelismConfig(),
        moe_balancing="none",
        resume_checkpoint=None,
    )


_FAMILIES = {"sft": _sft, "dpo": _dpo, "smpo": _smpo, "reward": _reward, "offline_grpo": _offline_grpo}


class _CollectorState(TrainerCallback):
    """Python's collector as each step begins: its frozen object count and whether it runs on its own."""

    def __init__(self):
        self.seen = []

    def on_step_begin(self, args, state, control, **kwargs):
        self.seen.append((gc.get_freeze_count(), gc.isenabled()))


@pytest.fixture(autouse=True)
def _collector_restored():
    gc.unfreeze()
    yield
    gc.unfreeze()
    gc.enable()


def _gc_callbacks(trainer) -> list[GCFreezeCallback]:
    return [cb for cb in trainer.callback_handler.callbacks if isinstance(cb, GCFreezeCallback)]


@pytest.mark.parametrize("family", list(_FAMILIES))
def test_every_trainer_family_installs_one_gc_freeze(tmp_path, family):
    (callback,) = _gc_callbacks(_FAMILIES[family](tmp_path))
    assert callback.collect_interval == 0


def test_halo_gc_freeze_off_installs_none(tmp_path, monkeypatch):
    monkeypatch.setenv("HALO_GC_FREEZE", "0")
    assert _gc_callbacks(_sft(tmp_path)) == []


def test_steps_run_with_the_train_start_objects_frozen(tmp_path):
    state = _CollectorState()
    trainer = _sft(tmp_path, [state])

    trainer.train()

    assert len(state.seen) == 2 and all(frozen > 0 and enabled for frozen, enabled in state.seen), state.seen
    assert gc.get_freeze_count() == 0


def test_a_collect_interval_turns_the_collector_off_and_collects_at_step_ends(tmp_path, monkeypatch):
    monkeypatch.setenv("HALO_GC_COLLECT_INTERVAL", "2")
    young = []
    collect = gc.collect

    def recording_collect(*args):
        if args == (1,):
            young.append(args)
        return collect(*args)

    monkeypatch.setattr(gc, "collect", recording_collect)
    state = _CollectorState()
    trainer = _sft(tmp_path, [state], max_steps=5)

    trainer.train()

    assert len(state.seen) == 5 and all(frozen > 0 and not enabled for frozen, enabled in state.seen), state.seen
    assert young == [(1,), (1,)], "steps 2 and 4 collect the young generations"
    assert gc.isenabled() and gc.get_freeze_count() == 0


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
