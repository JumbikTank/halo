#!/usr/bin/env python
"""Gemma Reward padding-free scoring: the pairs flattened into one document-isolated row score, pool and backpropagate
like the stock right-padded batch, across sliding windows, MoE layers and a pad-id token inside a row. In float64, so a
changed reduction order stays far below the tolerance while a changed computation does not."""

import types
from typing import Any, cast

import pytest
import torch
import torch.nn.functional as F
from transformers.models.gemma4 import Gemma4TextConfig

from halo.models.segment_markers import segment_markers_for
from halo.models.upstream.seq_cls_heads import Gemma4TextForSequenceClassification
from halo.trainers.reward.bradley_terry import DistributedRewardTrainer, _right_padded
from tests.common.models import TINY_GEMMA4_MOE_CONFIG

PAD = 0
WIDTH = 40  # past the tiny sliding window of 16


def _model() -> Gemma4TextForSequenceClassification:
    torch.manual_seed(0)
    fields: dict[str, Any] = {
        **TINY_GEMMA4_MOE_CONFIG,
        "layer_types": ["sliding_attention", "full_attention"],
        "pad_token_id": PAD,
        "num_labels": 1,
    }
    config = Gemma4TextConfig(**fields)
    config._attn_implementation = "sdpa"
    return Gemma4TextForSequenceClassification(config).double().eval()


def _batch(lengths: tuple[int, ...], pad_id_last: int | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    generator = torch.Generator().manual_seed(1)
    ids = torch.full((len(lengths), WIDTH), PAD)
    mask = torch.zeros_like(ids)
    for row, length in enumerate(lengths):
        ids[row, :length] = torch.randint(1, 128, (length,), generator=generator)
        mask[row, :length] = 1
    if pad_id_last is not None:
        ids[pad_id_last, lengths[pad_id_last] - 1] = PAD
    return ids, mask


def _padding_free(model, ids: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    trainer = types.SimpleNamespace(
        _top_level_model=lambda: model,
        _segment_markers=segment_markers_for(model.config),
        _padding_free_pad_id=PAD,
    )
    logits = DistributedRewardTrainer._padding_free_scores(
        cast(DistributedRewardTrainer, trainer), model, input_ids=ids, attention_mask=mask, use_cache=False
    ).logits
    assert logits is not None
    return logits


def _gradients(model, logits: torch.Tensor) -> list[torch.Tensor | None]:
    chosen, rejected = logits.squeeze(-1).chunk(2)
    loss = -F.logsigmoid(chosen - rejected).mean()
    return list(torch.autograd.grad(loss, list(model.parameters()), allow_unused=True))


@pytest.mark.parametrize(
    ("lengths", "pad_id_last"),
    [((40, 3, 23, 1), None), ((17, 17, 40, 40), None), ((9, 40, 5, 31), 2)],
    ids=["ragged", "full-rows", "pad-id-inside-row"],
)
def test_padding_free_scores_and_gradients_match_the_padded_batch(lengths, pad_id_last):
    model = _model()
    ids, mask = _batch(lengths, pad_id_last)
    stock = model(input_ids=ids, attention_mask=mask).logits
    flat = _padding_free(model, ids, mask)
    torch.testing.assert_close(flat, stock)
    for expected, actual in zip(_gradients(model, stock), _gradients(model, flat), strict=True):
        if expected is None or actual is None:
            assert expected is None and actual is None
        else:
            torch.testing.assert_close(actual, expected)


def test_only_right_padded_rows_are_flattened():
    _, mask = _batch((40, 3, 23, 1))
    assert _right_padded(mask)
    assert not _right_padded(mask.flip(dims=(1,)))
    empty = mask.clone()
    empty[3] = 0
    assert not _right_padded(empty)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
