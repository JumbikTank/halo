# ruff: noqa: PLC0415, T201  # imports run in the container; it reports by printing
"""One-B300 check of offline GRPO's padding-free full-logits forward (worktree commit 401576fa): isolation, parity with
the stock padded forward, and the varlen set reaching the flash kernel, on the tiny Muse Glimmer and Qwen3 models.

Usage, from this checkout (HALO_TREE defaults to it): modal run competition/experiments/modal_grpo_isolation_b300.py
It prints its findings; muse-offline-grpo-b300-isolation.json transcribes that run's log.
"""

import os
from pathlib import Path

import modal

TREE = Path(os.environ.get("HALO_TREE", Path(__file__).resolve().parents[2]))
REMOTE = "/opt/halo-tree"

image = modal.Image.from_registry("public.ecr.aws/whitecircle/halo:blackwell-1.3.0").entrypoint([])
if modal.is_local():
    for name in ("halo", "tests", "pyproject.toml"):
        path = TREE / name
        if path.is_dir():
            image = image.add_local_dir(path, f"{REMOTE}/{name}", ignore=["**/__pycache__/**"])
        else:
            image = image.add_local_file(path, f"{REMOTE}/{name}")
app = modal.App("halo-grpo-isolation-b300")

# (prompt, completion) lengths: every row but the longest prompt is left-padded, completions ragged.
LENGTHS = ((37, 120), (90, 15), (5, 64), (60, 1), (12, 200), (128, 33))


@app.function(image=image, gpu="B300:1", cpu=4, memory=32768, timeout=600, retries=0, max_containers=1)
def check() -> None:
    import copy
    import functools
    import sys
    import types

    try:
        Path("/proc/sys/net/ipv4/ip_local_port_range").write_text("32768 60999")
    except OSError as exc:
        print(f"port range not written: {exc}")
    sys.path.insert(0, REMOTE)
    os.chdir(REMOTE)

    import torch
    from transformers import modeling_flash_attention_utils as flash_utils

    from halo.data.collators.offline_grpo import OfflineGRPODataCollatorWithPadding
    from halo.model_loading.model_preparation import apply_family_patches
    from halo.models.attention.gpt_oss_sinks import SinksPolicy
    from halo.models.attention.selection import resolve_attn_implementation
    from halo.models.gradient_checkpointing import enable_scoped_gradient_checkpointing
    from halo.trainers.grpo.objective.offline_loss import offline_loss, offline_token_objective
    from halo.trainers.grpo.offline.offline_rules import padded_rows_refusal
    from halo.trainers.grpo.offline.trainer import OfflineGRPOTrainer
    from tests.common.packed_flash_varlen import set_attn_implementation
    from tests.common.tiny_models import TINY_DENSE_FAMILIES, tiny_family_model

    print(torch.cuda.get_device_name(0), torch.__version__)
    calls: list[dict] = []

    def recorded(fn, kind):
        @functools.wraps(fn)
        def wrapped(*args, **kwargs):
            cu = kwargs.get("cu_seqlens_q")
            windows = {k: v for k, v in kwargs.items() if "window" in k}
            calls.append({"kind": kind, "cu": None if cu is None else cu.tolist(), "windows": windows})
            return fn(*args, **kwargs)

        return wrapped

    def batch(vocab, changed_row=None):
        generator = torch.Generator().manual_seed(1)
        features = []
        for row, (prompt, completion) in enumerate(LENGTHS):
            ids = torch.randint(3, vocab, (prompt + completion,), generator=generator)
            if row == changed_row:
                ids = (ids + 7) % vocab
            features.append(
                {
                    "prompt_input_ids": ids[:prompt].tolist(),
                    "completion_input_ids": ids[prompt:].tolist(),
                    "group_id": row // 2,
                    "group_size": 2,
                    "advantage": (-1.0) ** row * (row + 1) / 4,
                }
            )
        out = OfflineGRPODataCollatorWithPadding(pad_token_id=0)(features)
        return {key: value.cuda() for key, value in out.items()}

    def logps(model, inputs, flattens):
        scorer = types.SimpleNamespace(_scores_full_logits=True, _padded_rows_reason=None if flattens else "padded")
        return OfflineGRPOTrainer._get_per_token_logps(scorer, model, *OfflineGRPOTrainer._joined_rows(inputs))

    def grads(model, values, inputs):
        per_token, _ = offline_token_objective(
            values, values, inputs["advantage"].to(values.dtype), policy_gradient_formulation="reinforce"
        )
        loss = offline_loss(
            per_token,
            inputs["completion_attention_mask"],
            inputs["group_size"],
            loss_type="dapo",
            max_completion_length=None,
        )
        params = [p for p in model.parameters() if p.requires_grad]
        return [g.float() if g is not None else None for g in torch.autograd.grad(loss, params, allow_unused=True)]

    def grad_error(expected, actual):
        worst_rel, num, den = 0.0, 0.0, 0.0
        for e, a in zip(expected, actual, strict=True):
            if e is None or a is None:
                assert e is None and a is None
                continue
            worst_rel = max(worst_rel, ((a - e).abs().max() / e.abs().max().clamp(min=1e-30)).item())
            num += float((a - e).pow(2).sum())
            den += float(e.pow(2).sum())
        return worst_rel, (num / den) ** 0.5

    for family in ("muse_glimmer", "qwen3"):
        torch.manual_seed(0)
        model = tiny_family_model(TINY_DENSE_FAMILIES[family], overrides={"initializer_range": 0.1, "head_dim": 128})
        reference = copy.deepcopy(model)
        impl = resolve_attn_implementation(model.config, None, torch.bfloat16, sinks_policy=SinksPolicy.LIVE)
        impl = apply_family_patches(model.config, impl)
        set_attn_implementation(model.config, impl)
        model = model.to("cuda", torch.bfloat16).train()
        set_attn_implementation(reference.config, "sdpa")
        reference = reference.to("cuda", torch.float32).train()
        vocab = model.config.get_text_config().vocab_size
        pc = types.SimpleNamespace(
            is_tp_mode=False,
            is_expert_tp_mode=False,
            is_cp_mode=False,
            is_pp_mode=False,
            lowp=types.SimpleNamespace(enabled=False),
        )
        print(
            f"\n=== {family}: resolved attn_implementation={impl!r}, gate={padded_rows_refusal(model.config, pc, 'auto')}"
        )
        flash_utils.lazy_import_flash_attention(impl)
        kernel = flash_utils._flash_varlen_fn
        print(f"varlen kernel: {getattr(kernel, '__module__', None)}.{getattr(kernel, '__qualname__', kernel)}")
        flash_utils._flash_varlen_fn = recorded(kernel, "varlen")
        dense_kernel = flash_utils._flash_fn
        flash_utils._flash_fn = recorded(dense_kernel, "dense")

        inputs = batch(vocab)
        attention = torch.cat([inputs["prompt_attention_mask"], inputs["completion_attention_mask"]], 1)
        print(f"left padding per row: {(inputs['prompt_attention_mask'] == 0).sum(1).tolist()}")
        lengths = attention.sum(1).tolist()
        expected_cu = [0, *torch.tensor(lengths).cumsum(0).tolist()]

        # 3. which kernel and boundaries each path's attention calls got
        layer_types = getattr(model.config.get_text_config(), "layer_types", None)
        for flattens in (False, True):
            calls.clear()
            with torch.no_grad():
                logps(model, inputs, flattens)
            kinds = {c["kind"] for c in calls}
            cus = {tuple(c["cu"]) for c in calls if c["cu"] is not None}
            print(
                f"{'flattened' if flattens else 'padded   '}: {len(calls)} attention calls, kinds={kinds}, "
                f"cu_seqlens sets={len(cus)}, cu == row lengths: {cus == {tuple(expected_cu)}}"
            )
            if layer_types:
                windows = [(layer, c["windows"]) for layer, c in zip(layer_types, calls, strict=False)]
                print(f"  per-layer windows (layer_type, window kwargs): {windows}")

        # 1. isolation
        with torch.no_grad():
            original = logps(model, inputs, True)
            for changed in (0, 2):
                altered = logps(model, batch(vocab, changed_row=changed), True)
                others = [row for row in range(len(LENGTHS)) if row != changed]
                same = torch.equal(original[others], altered[others])
                moved = not torch.equal(original[changed], altered[changed])
                print(
                    f"isolation: row {changed} changed -> other rows torch.equal={same}, row {changed} moved={moved}"
                )

        # 2. parity, and against an fp32 SDPA padded reference
        scored = inputs["completion_attention_mask"].bool()
        padded, flat = logps(model, inputs, False), logps(model, inputs, True)
        truth = logps(reference, inputs, False)
        print(
            f"logps max|flat-padded|={(flat - padded)[scored].abs().max().item():.3e} "
            f"max|padded-fp32|={(padded.float() - truth)[scored].abs().max().item():.3e} "
            f"max|flat-fp32|={(flat.float() - truth)[scored].abs().max().item():.3e} "
            f"(max|logp|={truth[scored].abs().max().item():.2f})"
        )
        g_padded, g_flat, g_truth = (
            grads(model, padded, inputs),
            grads(model, flat, inputs),
            grads(reference, truth, inputs),
        )
        print(
            "grads flat vs padded: worst per-param max rel {:.3e}, global rel L2 {:.3e}".format(
                *grad_error(g_padded, g_flat)
            )
        )
        print(
            "grads padded vs fp32: worst per-param max rel {:.3e}, global rel L2 {:.3e}".format(
                *grad_error(g_truth, g_padded)
            )
        )
        print(
            "grads flat   vs fp32: worst per-param max rel {:.3e}, global rel L2 {:.3e}".format(
                *grad_error(g_truth, g_flat)
            )
        )

        # The rows train with non-reentrant checkpointing: the varlen set must survive the recompute.
        enable_scoped_gradient_checkpointing(model, gradient_checkpointing_kwargs={"use_reentrant": False})
        calls.clear()
        flat_gc = logps(model, inputs, True)
        g_gc = grads(model, flat_gc, inputs)
        cus = {tuple(c["cu"]) for c in calls if c["cu"] is not None}
        print(
            f"checkpointed flat: {len(calls)} attention calls (forward + recompute), cu == row lengths: "
            f"{cus == {tuple(expected_cu)}}, logps torch.equal to unchecked: {torch.equal(flat_gc, flat)}"
        )
        print(
            "grads checkpointed vs unchecked flat: worst per-param max rel {:.3e}, global rel L2 {:.3e}".format(
                *grad_error(g_flat, g_gc)
            )
        )
        flash_utils._flash_varlen_fn = kernel
        flash_utils._flash_fn = dense_kernel


@app.local_entrypoint()
def main() -> None:
    check.remote()
