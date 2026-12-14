# Based on https://github.com/irajmoradi/halo/commit/ae8f2b5980c0b928b0322a1a66bb3200b18b9fd4
"""Python's cyclic garbage collector over a training loop: what is alive when training begins (model, data, trainer)
is frozen out of every later collection, so a full collection mid-step no longer walks it. Every trainer registers it
(``DistributedTrainerMixin``); ``HALO_GC_FREEZE`` and ``HALO_GC_COLLECT_INTERVAL`` are its switches."""

import gc

from transformers import TrainerCallback

from halo.env import env_flag, env_non_negative_int


class GCFreezeCallback(TrainerCallback):
    """One collection and ``gc.freeze`` at train begin, ``gc.unfreeze`` at train end. With ``collect_interval`` N > 0
    the automatic collector is also off in between, and the young generations are collected at every Nth step end,
    where every rank stands, instead of whenever one rank's allocation count trips mid-step. Moves no tensor or
    value."""

    def __init__(self, collect_interval: int = 0):
        self.collect_interval = collect_interval
        self._reenable = False

    def on_train_begin(self, args, state, control, **kwargs):
        gc.collect()
        gc.freeze()
        if self.collect_interval:
            self._reenable = gc.isenabled()
            gc.disable()

    def on_step_end(self, args, state, control, **kwargs):
        if self.collect_interval and state.global_step % self.collect_interval == 0:
            gc.collect(1)

    def on_train_end(self, args, state, control, **kwargs):
        if self._reenable:
            gc.enable()
            self._reenable = False
        gc.unfreeze()


def gc_freeze_callback() -> GCFreezeCallback | None:
    """The run's callback as the environment sets it; None under ``HALO_GC_FREEZE=0``."""
    if not env_flag("HALO_GC_FREEZE", True):
        return None
    return GCFreezeCallback(env_non_negative_int("HALO_GC_COLLECT_INTERVAL", 0))
