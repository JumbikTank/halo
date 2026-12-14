# Based on https://github.com/irajmoradi/halo/commit/ae8f2b5980c0b928b0322a1a66bb3200b18b9fd4
"""Python's cyclic garbage collector over a training loop: what is alive when training begins (model, data, trainer)
is frozen out of every later collection, so a full collection mid-step no longer walks it."""

import gc

from transformers import TrainerCallback


class GCFreezeCallback(TrainerCallback):
    """One collection and ``gc.freeze`` at train begin, ``gc.unfreeze`` at train end. Moves no tensor or value."""

    def on_train_begin(self, args, state, control, **kwargs):
        gc.collect()
        gc.freeze()

    def on_train_end(self, args, state, control, **kwargs):
        gc.unfreeze()
