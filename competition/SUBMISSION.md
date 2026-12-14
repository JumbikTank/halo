# Submission

*Modified by the team led by @JumbikTank for the Halo Competition.*

## Track

- Track: opt-mistral
- Model: mistralai/Mistral-Small-4-119B-2603
- Category (optimization tracks): async-rl
- Reference row (optimization tracks): mistral-small-4-offline-grpo-ep8
- Best-use tracks: modal, lovable, white-circle, openrouter, firecrawl
- Team lead: @JumbikTank
- Branch of the public fork that holds the final code: opt/mistral-offline-grpo

## What changed and why

Mistral scales attention queries by position, so the base sends each completion through the model alone. The offline trainer now packs each rank’s rows, restarting positions and passing document boundaries to FlashAttention. A separate Triton path batches the optimizer’s FP32 tensors while preserving the eager step’s rounding sequence.

## Result

**1.61 → 10.8 samples/s/GPU (6.7088×)**. 8×B300, seed 42, 100 steps, 3 interleaved repeats per side. [Kit result](experiments/mistral-small-4-offline-grpo-ep8/result.json) · [report](experiments/mistral-small-4-offline-grpo-ep8/report.txt).

- seq 6k, batch 8: 1.61 → 10.8

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure mistral-small-4-offline-grpo-ep8 --point 6144x8
```

About 6 minutes for the head command. First prepare the BF16 conversion per README.

## What it builds on

[Droptops: GRPO packing](https://github.com/Droptops/halo/tree/fa9ef5eac90c31c2d958f076e59c2692f5b24df2) · [Droptops: explicit FlashAttention boundaries](https://github.com/Droptops/halo/tree/488d05adecf33802d794096445e46b13fb57cc41) · [PyTorch: CUDA arithmetic](https://github.com/pytorch/pytorch/tree/70d99e998b4955e0049d13a98d77ae1b14db1f45/aten/src/ATen/native/cuda) · [solumos: an FP32 AdamW variant](https://github.com/solumos/halo/tree/84fff0187fa86b5f8d4854c2192d52b373af23ca)

## Limits

Gradient norms changed. The step-time gain is not a launch-time gain. Two cold and two subsequent launches exceeded the rerun budget on this host. Convert the BF16 weights once before measuring. Other devices and parallel layouts were not timed. Removed unrelated CPU preprocessing code. The training-only tree had a separate single-launch check. [Method and controls](https://huggingface.co/spaces/RealPepin/halo-padding-free/blob/main/mistral-offline-grpo.md).

## Acknowledgment

- Rules read and accepted by: @JumbikTank, 2026-12-01
