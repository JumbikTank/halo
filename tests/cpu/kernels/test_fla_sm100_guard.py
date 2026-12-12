"""The FLA Blackwell autotune guard (``halo/kernels/fla_sm100_guard.py``): on compute capability 10.x/11.x the
loop-carried-dot kernels of ``chunk_simple_gla`` tune only over ``num_warps <= num_stages``; elsewhere over FLA's own
lists, untouched."""

import pytest
import triton

from halo.kernels import fla_sm100_guard
from halo.kernels.fla_launch import triton_autotuner
from halo.kernels.fla_sm100_guard import GUARD_ENV, GUARDED_KERNELS, allowed_configs, install_fla_sm100_autotune_guard

# chunk_h's (num_warps, num_stages) grid is {1, 2, 4, 8} x {2, 3, 4}; these pairs miscompile on none.
_CHUNK_H_KEPT = {(1, 2), (1, 3), (1, 4), (2, 2), (2, 3), (2, 4), (4, 4)}


def _tuners():
    return {name: triton_autotuner(getattr(module, name)) for module, name in GUARDED_KERNELS}


@pytest.fixture
def tuners(monkeypatch):
    """Every guarded autotuner, its prune restored afterwards."""
    found = _tuners()
    for tuner in found.values():
        monkeypatch.setattr(tuner, "early_config_prune", tuner.early_config_prune)
        monkeypatch.setattr(tuner, "nargs", {}, raising=False)
    monkeypatch.delenv(GUARD_ENV, raising=False)
    return found


def _on_major(monkeypatch, major: int) -> None:
    monkeypatch.setattr(fla_sm100_guard, "_device_major", lambda: major)


@pytest.mark.parametrize("major", [10, 11])
def test_blackwell_tunes_over_the_configs_with_no_more_warps_than_stages(tuners, monkeypatch, major):
    _on_major(monkeypatch, major)
    install_fla_sm100_autotune_guard()
    for name, tuner in tuners.items():
        configs = list(tuner.configs)
        kept = tuner.prune_configs({})
        pairs = [(config.num_warps, config.num_stages) for config in kept]
        assert kept, name
        assert all(warps <= stages for warps, stages in pairs), (name, pairs)
        assert [config for config in configs if config not in kept] == [
            config for config in configs if config.num_warps > config.num_stages
        ], name
        assert tuner.configs == configs, f"{name}'s own list changed"
    for name in ("chunk_fwd_kernel_h", "chunk_bwd_kernel_dh"):
        kept = tuners[name].prune_configs({})
        assert {(config.num_warps, config.num_stages) for config in kept} == _CHUNK_H_KEPT, name
        assert len(kept) < len(tuners[name].configs), name


def test_hopper_tunes_over_flas_lists_untouched(tuners, monkeypatch):
    _on_major(monkeypatch, 9)
    before = {name: list(tuner.configs) for name, tuner in tuners.items()}
    install_fla_sm100_autotune_guard()
    for name, tuner in tuners.items():
        assert tuner.prune_configs({}) is tuner.configs, name
        assert tuner.configs == before[name], name


def test_installing_twice_wraps_once_after_the_prune_it_replaces(tuners, monkeypatch):
    _on_major(monkeypatch, 10)
    tuner = tuners["chunk_fwd_kernel_h"]
    first_two = list(tuner.configs[:2])
    tuner.early_config_prune = lambda configs, named_args, **kwargs: configs[:2]
    install_fla_sm100_autotune_guard()
    guard = tuner.early_config_prune
    install_fla_sm100_autotune_guard()
    assert tuner.early_config_prune is guard
    assert tuner.prune_configs({}) == allowed_configs(first_two)


def test_switched_off_leaves_the_kernels_alone(tuners, monkeypatch):
    monkeypatch.setenv(GUARD_ENV, "0")
    before = {name: tuner.early_config_prune for name, tuner in tuners.items()}
    install_fla_sm100_autotune_guard()
    assert {name: tuner.early_config_prune for name, tuner in tuners.items()} == before


def test_a_list_of_only_unsafe_configs_keeps_the_closest_one():
    configs = [
        triton.Config({}, num_warps=8, num_stages=2),
        triton.Config({}, num_warps=4, num_stages=3),
        triton.Config({}, num_warps=4, num_stages=2),
    ]
    assert allowed_configs(configs) == [configs[1]]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
