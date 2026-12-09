"""One process's clip hands torch's coefficient to AdamWBF16, which applies it inside its step: the weights and moments
are torch ``clip_grad_norm_``-then-step's bit for bit, and the reported norm is torch's. Anything the step cannot take
over keeps accelerate's in-place clip."""

from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
from accelerate.utils import DistributedType

from halo.optimizers.adamw_bf16 import AdamWBF16
from halo.trainers.parallelism.grad_clipping import GradientClippingMixin

MAX_NORM = 0.5
STEPS = 3


class _Trainer(GradientClippingMixin):
    """accelerate's clip on one process: torch's ``clip_grad_norm_`` over the parameters it is handed."""

    def __init__(self, optimizer, *, distributed_type=DistributedType.NO, scaler=None):
        self.optimizer = optimizer
        self.base_calls = 0

        def accelerate_clip(parameters, max_norm, norm_type=2):
            self.base_calls += 1
            return torch.nn.utils.clip_grad_norm_(parameters, max_norm, norm_type=norm_type)

        self.accelerator = SimpleNamespace(
            clip_grad_norm_=accelerate_clip, distributed_type=distributed_type, scaler=scaler
        )
        self._install_single_device_clip()


def _params(dtypes: tuple[torch.dtype, ...]) -> list[nn.Parameter]:
    generator = torch.Generator().manual_seed(0)
    # 37 elements: a tail block shorter than the step's vector width.
    return [nn.Parameter(torch.randn(37, 5, generator=generator).to(dtype)) for dtype in dtypes]


def _set_grads(params: list[nn.Parameter], step: int) -> None:
    generator = torch.Generator().manual_seed(100 + step)
    for p in params:
        p.grad = (torch.randn(p.shape, generator=generator) * 3).to(p.dtype)  # Well past MAX_NORM.


def _named(params: list[nn.Parameter]) -> list[tuple[str, nn.Parameter]]:
    return [(f"p{i}", p) for i, p in enumerate(params)]


def _train(dtypes, *, through_trainer: bool) -> tuple[list[nn.Parameter], torch.optim.Optimizer, list[torch.Tensor]]:
    params = _params(dtypes)
    optimizer = AdamWBF16(_named(params), lr=1e-2, weight_decay=0.1)
    trainer = _Trainer(optimizer)
    norms = []
    for step in range(STEPS):
        _set_grads(params, step)
        if through_trainer:
            grads = [p.grad.clone() for p in params]
            norms.append(trainer.accelerator.clip_grad_norm_(iter(params), MAX_NORM))
            assert trainer.base_calls == 0, "the clip fell back to accelerate's"
            assert all(torch.equal(p.grad, g) for p, g in zip(params, grads, strict=True)), "a gradient was scaled"
            assert optimizer._grad_scale is not None, "no coefficient reached the step"
        else:
            norms.append(torch.nn.utils.clip_grad_norm_(params, MAX_NORM))
        optimizer.step()
        optimizer.zero_grad()
    return params, optimizer, norms


@pytest.mark.parametrize(
    "dtypes",
    [(torch.bfloat16,) * 3, (torch.bfloat16, torch.float32, torch.bfloat16)],
    ids=["bf16", "bf16_fp32"],
)
def test_the_handed_over_coefficient_steps_as_torchs_clip_then_step(dtypes):
    got_params, got_optimizer, got_norms = _train(dtypes, through_trainer=True)
    want_params, want_optimizer, want_norms = _train(dtypes, through_trainer=False)

    for got, want in zip(got_norms, want_norms, strict=True):
        assert got.dtype == want.dtype and torch.equal(got, want), "the reported norm is not torch's"
    assert torch.clamp(MAX_NORM / (want_norms[0] + 1e-6), max=1.0) < 1, "premise: the clip binds"
    for got, want in zip(got_params, want_params, strict=True):
        assert torch.equal(got.detach(), want.detach())
        for key in ("exp_avg", "exp_avg_sq"):
            assert torch.equal(got_optimizer.state[got][key], want_optimizer.state[want][key]), key


def _clipped_in_place(trainer: _Trainer, params: list[nn.Parameter], max_norm: float) -> bool:
    _set_grads(params, 0)
    grads = [p.grad.clone() for p in params]
    norm = trainer.accelerator.clip_grad_norm_(params, max_norm)
    assert torch.equal(norm, torch.nn.utils.get_total_norm(grads))
    return trainer.base_calls == 1


def test_another_optimizer_keeps_accelerates_clip():
    params = _params((torch.bfloat16,) * 2)
    trainer = _Trainer(torch.optim.AdamW(params, lr=1e-2))
    assert _clipped_in_place(trainer, params, MAX_NORM)


def test_an_unclipped_norm_read_keeps_accelerates_clip():
    """HF reads the norm with an infinite threshold when clipping is off; there is nothing to hand over."""
    params = _params((torch.bfloat16,) * 2)
    trainer = _Trainer(AdamWBF16(_named(params)))
    assert _clipped_in_place(trainer, params, float("inf"))
    assert trainer.optimizer._grad_scale is None


def test_a_loss_scaler_keeps_accelerates_clip():
    """fp16's scaler must unscale the gradients before the norm, inside accelerate's clip."""
    params = _params((torch.bfloat16,) * 2)
    trainer = _Trainer(AdamWBF16(_named(params)), scaler=object())
    assert _clipped_in_place(trainer, params, MAX_NORM)


def test_a_distributed_accelerator_keeps_its_clip():
    """FSDP, DeepSpeed and XLA clip through their own engines."""
    params = _params((torch.bfloat16,) * 2)
    trainer = _Trainer(AdamWBF16(_named(params)), distributed_type=DistributedType.FSDP)
    assert _clipped_in_place(trainer, params, MAX_NORM)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
