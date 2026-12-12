"""The Blackwell (compute capability 10.x/11.x) autotune guard on FLA's loop-carried ``tl.dot`` kernels that
``chunk_simple_gla`` launches: Triton 3.6 miscompiles such loops on SM100 at ``num_warps > num_stages > 1`` and returns
silently wrong states (fla-org/flash-linear-attention#790, likely triton-lang/triton#8695; FLA's fix was reverted, and
FLA 0.6.0 restricts only its gated-delta-rule state kernel)."""

import logging

import torch
from fla.ops.common import chunk_h as fla_chunk_h
from fla.ops.common import chunk_o as fla_chunk_o
from triton import Config

from halo.env import env_flag
from halo.kernels.fla_launch import triton_autotuner

logger = logging.getLogger(__name__)

# Default on: a correctness guard. ``0`` leaves the kernels' configs as FLA ships them.
GUARD_ENV = "HALO_FLA_SM100_AUTOTUNE_GUARD"
GUARDED_MAJORS = (10, 11)
# The FLA kernels ``chunk_simple_gla`` launches, forward and backward, whose loop accumulates through ``tl.dot``.
# chunk_local_cumsum has no dot; Halo's own dq/dk/dg kernel runs on Hopper alone.
GUARDED_KERNELS = (
    (fla_chunk_h, "chunk_fwd_kernel_h"),  # the state over chunks, forward
    (fla_chunk_h, "chunk_bwd_kernel_dh"),  # the state gradient over chunks, backward
    (fla_chunk_o, "chunk_fwd_kernel_o"),  # the output, over key blocks
    (fla_chunk_o, "chunk_bwd_kernel_dqkwg"),  # dq, dk and dg, over value blocks
    (fla_chunk_o, "chunk_bwd_kernel_dv"),  # dv, over key blocks
)

_logged = False


def _device_major() -> int:
    """The current CUDA device's, which FLA's ``input_guard`` sets to the inputs' device before it launches."""
    return torch.cuda.get_device_capability()[0]


def allowed_configs(configs: list[Config]) -> list[Config]:
    """The configs with ``num_warps <= num_stages``; where there are none, the one closest to that."""
    kept = [config for config in configs if config.num_warps <= config.num_stages]
    return kept or [min(configs, key=lambda config: config.num_warps - config.num_stages)]


class _Sm100Prune:
    """An autotuner's ``early_config_prune``, after the one it replaces."""

    def __init__(self, kernel: str, previous):
        self.kernel = kernel
        self.previous = previous

    def __call__(self, configs: list[Config], named_args: dict, **kwargs) -> list[Config]:
        if self.previous is not None:
            configs = self.previous(configs, named_args, **kwargs)
        if _device_major() not in GUARDED_MAJORS:
            return configs
        kept = allowed_configs(configs)
        global _logged
        if len(kept) < len(configs) and not _logged:
            _logged = True
            logger.info(
                f"FLA on Blackwell: {self.kernel} tunes over {len(kept)} of {len(configs)} configs, those with "
                f"num_warps <= num_stages (fla-org/flash-linear-attention#790; {GUARD_ENV}=0 keeps all). The "
                "other loop-carried-dot kernels of chunk_simple_gla are pruned alike."
            )
        return kept


def install_fla_sm100_autotune_guard() -> None:
    """Idempotent; before the kernels' first launch. Each guarded kernel's autotuner gets a config prune that, on a
    device of major 10 or 11, keeps the configs with ``num_warps <= num_stages`` (at least one) and elsewhere returns
    the list it is handed, so Hopper tunes as before. The prune runs when a kernel first tunes a key, so installing it
    initializes no CUDA context, and Triton's disk cache of tuning results keys on the pruned configs. Raises where a
    guarded kernel is no longer an autotuned function in this FLA release."""
    if not env_flag(GUARD_ENV, True):
        return
    for module, name in GUARDED_KERNELS:
        tuner = triton_autotuner(getattr(module, name, None))
        if tuner is None:
            raise RuntimeError(
                f"{module.__name__}.{name} is not an autotuned FLA kernel here; update GUARDED_KERNELS in "
                f"{__name__} for this fla release, or set {GUARD_ENV}=0"
            )
        if not isinstance(tuner.early_config_prune, _Sm100Prune):
            tuner.early_config_prune = _Sm100Prune(name, tuner.early_config_prune)
