# ruff: noqa: PLC0415, T201, B023  # imports run in the container; it reports by printing; gap() runs within its loop
"""Gemma Reward v2 (padding-free pair scoring) parity probe on one B300: is the step-1 loss gap kernel noise or a bug?

Loads google/gemma-4-26B-A4B-it the way the Reward script does (Halo's loader, AutoModelForSequenceClassification,
num_labels 1, ``attn_implementation: sdpa`` -> ``sdpa_flex_sliding`` on CUDA, no EP), collates real Skywork pairs
with TRL's reward preparation and collator, then compares, on identical weights:
  a  stock right-padded bf16 forward          b  DistributedRewardTrainer._padding_free_scores (bf16)
  c  fp32 HF reference, padded, plain sdpa    c_flat  the same fp32 model through _padding_free_scores
  d  b with every attention call on plain sdpa  a_sdpa  a with every attention call on plain sdpa
  layout controls: a_wide (+1024 pad columns), a_perm / b_perm (pairs reordered), a_rep / b_rep (rerun)
plus document isolation, the attention path and mask each call saw, MoE top-k flips per layer, and the gradient of
one BT step per path.

Usage, from this checkout (HALO_TREE defaults to it):
  modal run competition/experiments/modal_gemma_reward_parity.py::prefetch   # CPU, fills the volume
  modal run competition/experiments/modal_gemma_reward_parity.py --tiny      # cheap GPU dry run
  modal run competition/experiments/modal_gemma_reward_parity.py             # one B300
"""

import json
import os
import time
from pathlib import Path

import modal

TREE = Path(os.environ.get("HALO_TREE", Path(__file__).resolve().parents[2]))
REMOTE = "/opt/halo-tree"
CACHE = "/cache"
MODEL = "google/gemma-4-26B-A4B-it"
REVISION = "4d7ae4984b7db7de8f8457170b3f1a419ee76d52"
DATASET = "Skywork/Skywork-Reward-Preference-80K-v0.2"
DATASET_REVISION = "9757870d81894c90216e92536bad48f41475d5d0"
DATASET_FILE = "data/train-00000-of-00001.parquet"
SEQ = 4096
# The gradient batch: long4's last two pairs, so the padded batch's activations fit beside the whole model on one GPU
# while its kernels stay the run's (padded global calls past the matmul budget on sdpa, the flattened row on varlen).
GRAD_PAIRS = (2, 3)
OUT = Path(__file__).with_name("gemma-reward-b300-parity.json")

image = modal.Image.from_registry("public.ecr.aws/whitecircle/halo:blackwell-1.3.0").entrypoint([])
if modal.is_local():
    for name in ("halo", "tests", "scripts", "pyproject.toml"):
        path = TREE / name
        if path.is_dir():
            image = image.add_local_dir(path, f"{REMOTE}/{name}", ignore=["**/__pycache__/**"])
        else:
            image = image.add_local_file(path, f"{REMOTE}/{name}")
app = modal.App("halo-gemma-v2-parity")
cache = modal.Volume.from_name("halo-gemma4-parity-cache", create_if_missing=True)


@app.function(image=image, cpu=8, memory=16384, timeout=3600, retries=0, max_containers=1, volumes={CACHE: cache})
def prefetch() -> str:
    from huggingface_hub import hf_hub_download, snapshot_download

    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    start = time.monotonic()
    hub = f"{CACHE}/hf/hub"
    snapshot_download(
        MODEL,
        revision=REVISION,
        cache_dir=hub,
        token=False,
        allow_patterns=["*.json", "*.safetensors", "*.jinja", "tokenizer*"],
        max_workers=16,
    )
    hf_hub_download(DATASET, DATASET_FILE, repo_type="dataset", revision=DATASET_REVISION, cache_dir=hub, token=False)
    cache.commit()
    return f"prefetched in {time.monotonic() - start:.0f}s"


# ---------------------------------------------------------------------------------------------------------------------
# The probe, run inside the GPU container.


def _probe(tiny: bool) -> dict:
    import sys
    import types
    from typing import cast

    sys.path.insert(0, REMOTE)
    import torch
    import torch.nn.functional as F
    from datasets import Dataset
    from huggingface_hub import hf_hub_download
    from transformers import AutoModelForSequenceClassification
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
    from trl.trainer.reward_trainer import DataCollatorForPreference

    import halo.models.attention.sdpa_flex_sliding as fs
    import halo.models.upstream.seq_cls_heads  # noqa: F401  registers the Gemma 4 score heads
    from halo.data.pipeline.preferences import drop_empty_reply_pairs
    from halo.distributed.parallelism_config import ParallelismConfig
    from halo.model_loading.parallel.loader import load_distributed_model
    from halo.models.attention.selection import effective_attn_implementation
    from halo.models.segment_markers import segment_markers_for
    from halo.trainers.reward.bradley_terry import DistributedRewardTrainer, _right_padded
    from scripts.benchmarks.reference.preference_data import prepare_reward_pairs

    result: dict = {"tiny": tiny}
    clock = time.monotonic()

    def stage(name: str) -> None:
        nonlocal clock
        now = time.monotonic()
        result.setdefault("stage_s", {})[name] = round(now - clock, 1)
        clock = now
        print(
            f"[stage] {name}: {result['stage_s'][name]}s  mem {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB",
            flush=True,
        )

    hub = f"{CACHE}/hf/hub"
    if tiny:
        source = _build_tiny_checkpoint(hub)
        revision = None
    else:
        # The prefetch took weights, configs and tokenizer only, which local_files_only calls an incomplete snapshot.
        source = f"{hub}/models--{MODEL.replace('/', '--')}/snapshots/{REVISION}"
        assert os.path.isfile(f"{source}/config.json"), source
        revision = None  # a local snapshot directory
    parquet = hf_hub_download(
        DATASET, DATASET_FILE, repo_type="dataset", revision=DATASET_REVISION, cache_dir=hub, token=False
    )
    stage("resolve")

    # ---- 1. The model, as reward_model.py loads it on one GPU without EP.
    model, tokenizer = load_distributed_model(
        model_name_or_path=source,
        parallelism_config=ParallelismConfig(max_concurrent_loading=0),
        dtype=torch.bfloat16,
        trust_remote_code=False,
        attn_implementation="sdpa",
        model_config_overrides={"num_labels": 1},
        model_class=AutoModelForSequenceClassification,
        revision=revision,
    )
    device = next(model.parameters()).device
    text_config = model.config.get_text_config()
    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    result["model"] = {
        "class": f"{type(model).__module__}.{type(model).__name__}",
        "backbone": type(model.model).__name__,
        "language_model": type(getattr(model.model, "language_model", model.model)).__name__,
        "experts": sorted({type(m).__name__ for n, m in model.named_modules() if n.endswith(".experts")}),
        "attn_requested": "sdpa",
        "attn_effective": effective_attn_implementation(model.config),
        "attn_config": model.config._attn_implementation,
        "attn_text_config": text_config._attn_implementation,
        "device": str(device),
        "dtype": str(next(model.parameters()).dtype),
        "fp32_matmul_precision": torch.get_float32_matmul_precision(),
        "collator_pad_id": pad,
        "text_config_pad_id": text_config.pad_token_id,
        "segment_markers": str(segment_markers_for(model.config)),
        "torch": torch.__version__,
        "gpu": torch.cuda.get_device_name(),
    }
    print(json.dumps(result["model"], indent=1), flush=True)
    stage("load_bf16")
    layer_types = list(text_config.layer_types)
    last = len(layer_types) - 1
    grad_layers = sorted({0, layer_types.index("full_attention"), last // 2, last})

    # ---- 2. Real pairs, as TRL's reward preparation and collator build them.
    raw = Dataset.from_parquet(parquet).select(range(400))
    raw = drop_empty_reply_pairs(raw, "train", num_proc=1)
    raw = raw.select_columns([c for c in ("prompt", "chosen", "rejected") if c in raw.column_names])
    prepared = prepare_reward_pairs(raw, tokenizer, SEQ)
    pairs = [r for r in prepared if r["chosen_ids"] != r["rejected_ids"]]
    first = pairs[:4]
    long_pairs = [r for r in pairs[4:] if max(len(r["chosen_ids"]), len(r["rejected_ids"])) > 1100][:4]
    collator = DataCollatorForPreference(pad_token_id=pad)

    def collate(rows) -> dict:
        batch = collator([{"chosen_ids": r["chosen_ids"], "rejected_ids": r["rejected_ids"]} for r in rows])
        return {"input_ids": batch["input_ids"].to(device), "attention_mask": batch["attention_mask"].to(device)}

    batches = {"first4": collate(first), "long4": collate(long_pairs)}
    grad_batch = collate([long_pairs[i] for i in GRAD_PAIRS])
    result["gradient_batch"] = {
        "pairs_of_long4": list(GRAD_PAIRS),
        "lengths": grad_batch["attention_mask"].sum(1).tolist(),
    }
    for name, batch in batches.items():
        lengths = batch["attention_mask"].sum(1).tolist()
        assert _right_padded(batch["attention_mask"]), name
        result.setdefault("batches", {})[name] = {
            "lengths": lengths,
            "width": batch["input_ids"].shape[1],
            "real_tokens": sum(lengths),
        }
    print(json.dumps(result["batches"]), flush=True)
    stage("data")

    # ---- Instrumentation: the path each attention call took, the masks it saw, the routes each router chose.
    state: dict = {"path": None, "force_sdpa": False, "records": None, "masks": None, "documents": None}
    for name in ("_matmul_global_attention", "_block_sparse_attention", "_varlen_causal_attention"):
        inner = getattr(fs, name)

        def tagged(*args, _inner=inner, _name=name, **kwargs):
            state["path"] = _name.strip("_")
            return _inner(*args, **kwargs)

        setattr(fs, name, tagged)
    causal_documents = fs.causal_documents

    def seen_documents(mask):
        documents = causal_documents(mask)
        if state["documents"] is not None and documents is not None:
            state["documents"].append(documents[0].tolist())
        return documents

    fs.causal_documents = seen_documents  # pyrefly: ignore[bad-assignment]  a recording wrapper with the same call
    flex_attention = fs.flex_sliding_attention
    sdpa_attention = ALL_ATTENTION_FUNCTIONS["sdpa"]

    def recorded(module, query, key, value, attention_mask, *args, **kwargs):
        state["path"] = None
        if state["force_sdpa"]:
            out = sdpa_attention(module, query, key, value, attention_mask, *args, **kwargs)
            path = "forced_sdpa"
        else:
            out = flex_attention(module, query, key, value, attention_mask, *args, **kwargs)
            path = state["path"] or "sdpa_fallback"
        window = kwargs.get("sliding_window")
        if state["records"] is not None:
            state["records"].append(
                {
                    "layer": module.layer_idx,
                    "window": window,
                    "path": path,
                    "q": list(query.shape),
                    "mask": None if attention_mask is None else list(attention_mask.shape),
                }
            )
        if state["masks"] is not None:
            state["masks"].setdefault(window, attention_mask)
        if state.get("capture") is not None and window not in state["capture"]:
            state["capture"][window] = (
                module,
                query.detach().clone(),
                key.detach().clone(),
                value.detach().clone(),
                attention_mask,
                kwargs.get("scaling"),
            )
        return out

    ALL_ATTENTION_FUNCTIONS["sdpa_flex_sliding"] = recorded

    routes: dict = {}
    route_state: dict = {"label": None, "real": None}

    def router_hook(index):
        def hook(_module, _args, out):
            if route_state["label"] is None:
                return
            top = out[2]
            if route_state["real"] is not None:
                top = top[route_state["real"]]
            routes.setdefault(route_state["label"], {})[index] = top.to(torch.int16).cpu()

        return hook

    def hook_routers(net) -> list:
        routers = [m for _, m in net.named_modules() if type(m).__name__ == "Gemma4TextRouter"]
        return [m.register_forward_hook(router_hook(i)) for i, m in enumerate(routers)]

    router_handles = hook_routers(model)
    result["model"]["routers_hooked"] = len(router_handles)

    # ---- Scoring helpers.
    def trainer_stub(net):
        return cast(
            DistributedRewardTrainer,
            types.SimpleNamespace(
                _top_level_model=lambda: net,
                _segment_markers=segment_markers_for(net.config),
                _padding_free_pad_id=pad,
            ),
        )

    def stock(net, batch) -> torch.Tensor:
        return net(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"], use_cache=False).logits

    def flat(net, batch) -> torch.Tensor:
        logits = DistributedRewardTrainer._padding_free_scores(
            trainer_stub(net), net, input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]
        ).logits
        assert logits is not None
        return logits

    def bt_loss(scores: torch.Tensor) -> torch.Tensor:
        chosen, rejected = scores.float().squeeze(-1).chunk(2)
        return -F.logsigmoid(chosen - rejected).mean()

    def reorder(batch, order) -> dict:
        return {k: v[order] for k, v in batch.items()}

    def widen(batch, extra) -> dict:
        return {
            "input_ids": F.pad(batch["input_ids"], (0, extra), value=pad),
            "attention_mask": F.pad(batch["attention_mask"], (0, extra), value=0),
        }

    pair_perm = [2, 0, 3, 1]
    row_perm = pair_perm + [p + 4 for p in pair_perm]

    def per_row_routes(label: str, batch, order) -> dict:
        """Each layer's routes as one [real tokens, k] tensor in the canonical row order."""
        lengths = batch["attention_mask"].sum(1).tolist()
        out = {}
        for layer, top in routes.pop(label).items():
            rows = list(top.split(lengths))
            canonical = [None] * len(rows)
            for position, original in enumerate(order):
                canonical[original] = rows[position]
            out[layer] = torch.cat(canonical)
        return out

    scores: dict = {}
    route_sets: dict = {}

    def run(label: str, fn, net, batch, *, order=None, force_sdpa=False, record=False, masks=False, grad=False):
        order = list(range(batch["input_ids"].shape[0])) if order is None else order
        flattened = fn is flat
        state["force_sdpa"] = force_sdpa
        state["records"] = [] if record else None
        state["masks"] = {} if masks else None
        state["documents"] = [] if record else None
        route_state["label"] = label
        route_state["real"] = None if flattened else batch["attention_mask"].reshape(-1).bool()
        with torch.set_grad_enabled(grad):
            out = fn(net, batch)
        route_state["label"] = None
        state["force_sdpa"] = False
        canonical = out.detach().float().squeeze(-1)[[order.index(i) for i in range(len(order))]].cpu()
        scores[label] = canonical
        if label in routes:
            route_sets[label] = per_row_routes(label, batch, order)
        return out

    # ---- 3/5. bf16 paths on both batches, forward-only (the scores the loss reads), plus the layout controls.
    model.train()
    calls: dict = {}
    mask_checks: dict = {}
    for name, batch in batches.items():
        for label, fn, kwargs in (
            ("a", stock, {"record": True, "masks": True}),
            ("b", flat, {"record": True, "masks": True}),
            ("a_rep", stock, {}),
            ("b_rep", flat, {}),
            ("a_sdpa", stock, {"force_sdpa": True, "record": True}),
            ("d", flat, {"force_sdpa": True, "record": True}),
        ):
            run(f"{name}/{label}", fn, model, batch, **kwargs)
            if kwargs.get("record"):
                calls[f"{name}/{label}"] = _summarize_calls(state["records"], state["documents"])
            if kwargs.get("masks"):
                mask_checks[f"{name}/{label}"] = _check_masks(
                    state["masks"], batch["attention_mask"], flattened=fn is flat, window=text_config.sliding_window
                )
                state["masks"] = None
        run(f"{name}/a_wide", stock, model, widen(batch, 1024))
        run(f"{name}/a_perm", stock, model, reorder(batch, row_perm), order=row_perm)
        run(f"{name}/b_perm", flat, model, reorder(batch, row_perm), order=row_perm)
        stage(f"bf16_{name}")
    result["attention_calls"] = calls
    result["mask_checks"] = mask_checks
    print(json.dumps({"calls": calls, "masks": mask_checks}, indent=1)[:6000], flush=True)

    # ---- 4. Isolation: perturb one document's tokens (same length); every other document's flattened score must
    # not move. The control makes the flattened row one causal document (positions never restart), so a later document
    # must move, or the zero proves nothing.
    isolation: dict = {}
    generator = torch.Generator(device="cpu").manual_seed(0)
    for name, batch in batches.items():
        lengths = batch["attention_mask"].sum(1).tolist()
        for victim in (0, 3):
            perturbed = {k: v.clone() for k, v in batch.items()}
            n = lengths[victim]
            noise = torch.randint(1000, 200000, (max(n - 2, 0),), generator=generator).to(device)
            perturbed["input_ids"][victim, 1 : n - 1] = noise
            entry = {}
            for label, fn, force in (("flat", flat, False), ("flat_sdpa", flat, True), ("stock", stock, False)):
                base = run(f"iso/{label}", fn, model, batch, force_sdpa=force).detach().float().squeeze(-1)
                moved = run(f"iso/{label}*", fn, model, perturbed, force_sdpa=force).detach().float().squeeze(-1)
                others = [i for i in range(8) if i != victim]
                diff = (moved[others] - base[others]).abs()
                entry[label] = {
                    "others_equal": bool(torch.equal(moved[others], base[others])),
                    "others_max_abs": diff.max().item(),
                    "victim_abs": (moved[victim] - base[victim]).abs().item(),
                }
            entry["control_one_document"] = _one_document_control(model, batch, perturbed, victim, pad)
            isolation[f"{name}/row{victim}"] = entry
            routes.clear()
    result["isolation"] = isolation
    print(json.dumps(isolation, indent=1), flush=True)
    stage("isolation")

    # ---- Kernel-level check: one real sliding and one real global call of each layout, replayed through the path
    # the run takes and through plain bf16 sdpa, forward and backward, against fp32 eager attention.
    kernels: dict = {}
    assert _right_padded(grad_batch["attention_mask"])
    for label, fn in (("a", stock), ("b", flat)):
        state["capture"] = {}
        run(f"capture/{label}", fn, model, grad_batch)
        captured, state["capture"] = state["capture"], None
        real = None if fn is flat else grad_batch["attention_mask"].bool()
        for window, entry in captured.items():
            kernels[f"{label}/{'sliding' if window else 'global'}"] = _kernel_check(
                entry, real, flex_attention, sdpa_attention, state
            )
        del captured
        routes.clear()
        torch.cuda.empty_cache()
    result["kernels"] = kernels
    print(json.dumps(kernels, indent=1), flush=True)
    stage("kernels")

    # ---- Gradient of one BT step per path, experts frozen (their weight gradients alone would not fit beside the
    # padded activations); the norms over every trainable tensor, and a subset kept for cosines against fp32.
    for n, p in model.named_parameters():
        if ".experts" in n:
            p.requires_grad_(False)
    grads: dict = {}
    grad_subsets: dict = {}
    for label, fn, force in (
        ("a", stock, False),
        ("a_sdpa", stock, True),
        ("b", flat, False),
        ("d", flat, True),
        ("a_wide", stock, False),
        ("b_perm", flat, False),
    ):
        b = widen(grad_batch, 1024) if label == "a_wide" else grad_batch
        if label == "b_perm":
            b = reorder(grad_batch, [1, 0, 3, 2])
        try:
            grads[label], grad_subsets[label] = _gradient(model, fn, b, force, bt_loss, state, grad_layers)
        except torch.OutOfMemoryError as error:
            grads[label] = {"error": f"OOM: {error}"[:300]}
        routes.clear()
        model.zero_grad(set_to_none=True)
        torch.cuda.empty_cache()
        print(label, json.dumps(grads[label]), flush=True)
    stage("gradients_bf16")

    # Weights the fp32 reference must share with the Halo model.
    named = dict(model.named_parameters())
    score_weight = model.score.weight.detach().float().cpu()
    spot = {}
    for key in named:
        if key.endswith(
            (
                "embed_tokens.weight",
                "layers.0.self_attn.q_proj.weight",
                "layers.5.self_attn.k_proj.weight",
                "layers.29.router.proj.weight",
                "language_model.norm.weight",
            )
        ):
            spot[key] = named[key].detach().float().cpu()
    for handle in router_handles:
        handle.remove()
    del model, named
    torch.cuda.empty_cache()
    stage("free_bf16")

    # ---- 3c. fp32 reference: stock HF classes, eager experts, plain sdpa, on the same checkpoint and score head.
    reference = AutoModelForSequenceClassification.from_pretrained(
        source,
        num_labels=1,
        dtype=torch.float32,
        attn_implementation="sdpa",
        experts_implementation="eager",
        device_map={"": device.index or 0},
    )
    reference.score.weight.data.copy_(score_weight)
    reference_named = dict(reference.named_parameters())
    result["fp32_weights_match"] = {
        key: bool(torch.equal(reference_named[key].detach().bfloat16().float().cpu(), value))
        for key, value in spot.items()
        if key in reference_named
    }
    result["fp32_weights_unmatched_names"] = [key for key in spot if key not in reference_named]
    result["fp32_attn"] = reference.config.get_text_config()._attn_implementation
    result["fp32_experts"] = sorted({type(m).__name__ for n, m in reference.named_modules() if n.endswith(".experts")})
    hook_routers(reference)
    reference.train()
    for name, batch in batches.items():
        run(f"{name}/c", stock, reference, batch)
        run(f"{name}/c_flat", flat, reference, batch)
    stage("fp32")

    # fp32 gradients of the same BT step, recomputed layer by layer (checkpointing changes no value of a stock layer).
    for n, p in reference.named_parameters():
        if ".experts" in n:
            p.requires_grad_(False)
    reference.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    for label, fn, b in (
        ("c", stock, grad_batch),
        ("c_flat", flat, grad_batch),
        ("c_wide", stock, widen(grad_batch, 1024)),
    ):
        try:
            grads[label], grad_subsets[label] = _gradient(reference, fn, b, False, bt_loss, state, grad_layers)
        except torch.OutOfMemoryError as error:
            grads[label] = {"error": f"OOM: {error}"[:300]}
        routes.clear()
        reference.zero_grad(set_to_none=True)
        torch.cuda.empty_cache()
        print(label, json.dumps(grads[label]), flush=True)
    labels = list(grad_subsets)
    grads["compare"] = {
        f"{x}-{y}": _grad_compare(grad_subsets[x], grad_subsets[y])
        for i, x in enumerate(labels)
        for y in labels[i + 1 :]
    }
    result["gradients"] = grads
    result["gradient_layers"] = grad_layers
    stage("gradients_fp32")

    # ---- Summaries.
    summary: dict = {}
    for name in batches:
        s = {label.split("/", 1)[1]: v for label, v in scores.items() if label.startswith(f"{name}/")}
        losses = {label: bt_loss(v.unsqueeze(-1)).item() for label, v in s.items()}

        def gap(x, y):
            delta = (s[x] - s[y]).abs()
            return {"max_abs": delta.max().item(), "mean_abs": delta.mean().item(), "loss_diff": losses[x] - losses[y]}

        pairs_to_compare = [
            ("a", "b"),
            ("a", "c"),
            ("b", "c"),
            ("c_flat", "c"),
            ("d", "c"),
            ("a_sdpa", "c"),
            ("a", "a_sdpa"),
            ("b", "d"),
            ("a", "a_rep"),
            ("b", "b_rep"),
            ("a", "a_wide"),
            ("a", "a_perm"),
            ("b", "b_perm"),
            ("a_sdpa", "d"),
        ]
        summary[name] = {
            "scores": {label: [round(x, 5) for x in v.tolist()] for label, v in s.items()},
            "max_abs_score": {label: v.abs().max().item() for label, v in s.items()},
            "bt_loss": losses,
            "diffs": {f"{x}-{y}": gap(x, y) for x, y in pairs_to_compare},
        }
        routing = {}
        for x, y in (
            ("a", "b"),
            ("a", "c"),
            ("b", "c"),
            ("a", "a_wide"),
            ("a", "a_perm"),
            ("a", "a_rep"),
            ("b", "d"),
            ("a", "a_sdpa"),
            ("c", "c_flat"),
        ):
            left, right = route_sets.get(f"{name}/{x}"), route_sets.get(f"{name}/{y}")
            if left and right:
                routing[f"{x}-{y}"] = _route_flips(left, right)
        summary[name]["routing"] = routing
    result["summary"] = summary
    stage("summary")
    result["peak_gib"] = torch.cuda.max_memory_allocated() / 2**30
    return result


def _summarize_calls(records: list, documents: list) -> dict:
    from collections import Counter

    tally = Counter(f"{'sliding' if r['window'] else 'global'}:{r['path']}" for r in records)
    shapes = sorted({json.dumps({k: r[k] for k in ("window", "q", "mask")}) for r in records})
    return {
        "paths": dict(tally),
        "calls": len(records),
        "shapes": [json.loads(s) for s in shapes],
        "varlen_cu_seqlens": documents[0] if documents else None,
    }


def _check_masks(masks: dict, attention_mask, *, flattened: bool, window: int) -> dict:
    """Each distinct mask against the one it must be: causal within a document (a row's real tokens), plus the window
    on sliding layers. For the padded batch only real queries are held to it."""
    import torch

    out = {}
    lengths = attention_mask.sum(1)
    device = attention_mask.device
    for layer_window, mask in masks.items():
        kind = "sliding" if layer_window else "global"
        if mask is None:
            out[kind] = {"mask": None}
            continue
        if flattened:
            documents = torch.repeat_interleave(torch.arange(len(lengths), device=device), lengths)
            positions = torch.arange(documents.numel(), device=device)
            allowed = (documents[:, None] == documents[None]) & (positions[None] <= positions[:, None])
            if layer_window:
                allowed &= positions[:, None] - positions[None] < layer_window
            got = mask[0, 0].bool()
            cross = (got & (documents[:, None] != documents[None])).sum().item()
            out[kind] = {
                "shape": list(mask.shape),
                "dtype": str(mask.dtype),
                "exact": bool(torch.equal(got, allowed)),
                "cross_document_allowed": cross,
                "window": layer_window,
            }
        else:
            width = attention_mask.shape[1]
            positions = torch.arange(width, device=device)
            exact, mismatched = True, 0
            for row, length in enumerate(lengths.tolist()):
                allowed = (positions[None] <= positions[:, None]) & (positions[None] < length)
                if layer_window:
                    allowed &= positions[:, None] - positions[None] < layer_window
                got = mask[row, 0].bool()
                bad = (got[:length] != allowed[:length]).sum().item()
                mismatched += bad
                exact &= bad == 0
            out[kind] = {
                "shape": list(mask.shape),
                "dtype": str(mask.dtype),
                "real_queries_exact": exact,
                "mismatched": mismatched,
                "window": layer_window,
            }
    return out


def _route_flips(left: dict, right: dict) -> dict:
    """Per layer: the fraction of real tokens whose top-k expert set differs, and of expert slots that differ."""
    import torch

    tokens, slots = [], []
    for layer in sorted(left):
        a, b = left[layer].long(), right[layer].long()
        experts = int(max(a.max(), b.max())) + 1
        one_a = torch.zeros(a.shape[0], experts, dtype=torch.bool).scatter_(1, a, True)
        one_b = torch.zeros(b.shape[0], experts, dtype=torch.bool).scatter_(1, b, True)
        differing = (one_a & ~one_b).sum(1)
        tokens.append((differing > 0).float().mean().item())
        slots.append(differing.float().mean().item() / a.shape[1])
    return {
        "token_set_differs_per_layer": [round(x, 4) for x in tokens],
        "token_set_differs_mean": sum(tokens) / len(tokens),
        "slot_differs_mean": sum(slots) / len(slots),
        "first_layer_with_flip": next((i for i, x in enumerate(tokens) if x > 0), None),
    }


def _one_document_control(model, batch, perturbed, victim: int, pad: int) -> dict:
    """The flattened row with positions 0..total-1: one causal document, so documents after the victim must move."""
    import torch

    def scores(b):
        mask = b["attention_mask"]
        lengths = mask.sum(1)
        ids = b["input_ids"][mask.bool()].unsqueeze(0)
        positions = torch.arange(ids.shape[1], device=ids.device).unsqueeze(0)
        captured = []
        handle = model.score.register_forward_hook(lambda _m, _a, out: captured.append(out))
        try:
            with torch.no_grad():
                model(input_ids=ids, position_ids=positions, use_cache=False)
        finally:
            handle.remove()
        columns = torch.arange(b["input_ids"].shape[1], device=ids.device)
        last = (columns * (b["input_ids"] != pad)).argmax(dim=1)
        return captured[0][0, lengths.cumsum(0) - lengths + last].float().squeeze(-1)

    base, moved = scores(batch), scores(perturbed)
    later = list(range(victim + 1, 8))
    earlier = list(range(victim))
    return {
        "later_max_abs": (moved[later] - base[later]).abs().max().item() if later else None,
        "earlier_max_abs": (moved[earlier] - base[earlier]).abs().max().item() if earlier else None,
    }


def _group(name: str) -> str:
    if name.startswith("score"):
        return "score"
    if ".experts" in name:
        return "experts"
    if ".router." in name:
        return "router"
    if ".self_attn." in name:
        return "attention"
    if "embed" in name:
        return "embeddings"
    return "other"


def _gradient(net, fn, batch, force_sdpa: bool, bt_loss, state: dict, layers: list) -> tuple[dict, dict]:
    """One BT backward. Returns the loss, scores and per-group norms over every trainable tensor, and on the host the
    gradients of the score head, of every non-expert tensor of ``layers`` and the final norm, and the embedding rows of
    the batch's tokens."""
    import torch

    net.zero_grad(set_to_none=True)
    state["force_sdpa"] = force_sdpa
    try:
        with torch.enable_grad():
            scores = fn(net, batch)
            loss = bt_loss(scores)
            loss.backward()
    finally:
        state["force_sdpa"] = False
    totals: dict = {}
    subset: dict = {}
    keep = tuple(f".layers.{i}." for i in layers)
    ids = batch["input_ids"][batch["attention_mask"].bool()].unique()
    for name, p in net.named_parameters():
        if p.grad is None:
            continue
        group = _group(name)
        totals[group] = totals.get(group, 0.0) + p.grad.float().pow(2).sum().item()
        if name.endswith("embed_tokens.weight"):
            subset["embed_rows"] = p.grad[ids].float().cpu()
        elif group != "experts" and (
            any(k in name for k in keep)
            or group == "score"
            or name.endswith(".norm.weight")
            and ".layers." not in name
        ):
            subset[name] = p.grad.float().cpu()
    norms = {k: v**0.5 for k, v in totals.items()}
    norms["total_non_expert"] = sum(v for k, v in totals.items() if k != "experts") ** 0.5
    info = {
        "loss": loss.item(),
        "scores": [round(x, 5) for x in scores.detach().float().squeeze(-1).tolist()],
        "norms": norms,
        "subset_tensors": len(subset),
    }
    return info, subset


def _grad_compare(x: dict, y: dict) -> dict:
    """Cosine and ``|x - y| / |y|`` over the shared subset, overall and per group."""
    sums: dict = {}
    for name in x.keys() & y.keys():
        a, b = x[name].double(), y[name].double()
        group = "embed_rows" if name == "embed_rows" else _group(name)
        for key in (group, "all"):
            s = sums.setdefault(key, [0.0, 0.0, 0.0, 0.0])
            s[0] += (a * b).sum().item()
            s[1] += a.pow(2).sum().item()
            s[2] += b.pow(2).sum().item()
            s[3] += (a - b).pow(2).sum().item()
    return {
        key: {
            "cos": round(s[0] / max((s[1] * s[2]) ** 0.5, 1e-300), 5),
            "rel": round((s[3] / max(s[2], 1e-300)) ** 0.5, 5),
            "norm_ratio": round((s[1] / max(s[2], 1e-300)) ** 0.5, 5),
        }
        for key, s in sums.items()
    }


def _kernel_check(entry, real, flex_attention, sdpa_attention, state: dict) -> dict:
    """Replay one captured attention call through Halo's dispatcher (the path the run takes) and plain bf16 sdpa,
    forward and backward with one random upstream gradient, against fp32 eager attention. ``real`` [B, S] marks the
    queries held to it (every token of a flattened row); padding queries get a zero upstream gradient."""
    import torch

    module, query, key, value, mask, scaling = entry
    window = getattr(module, "sliding_window", None)
    batch, heads, seq, _ = query.shape
    real = torch.ones(batch, seq, dtype=torch.bool, device=query.device) if real is None else real
    generator = torch.Generator(device=query.device).manual_seed(1)
    upstream = (
        torch.randn(batch, seq, heads, value.shape[-1], device=query.device, dtype=query.dtype, generator=generator)
        * real[:, :, None, None]
    )

    def through(kind: str):
        q, k, v = (t.clone().requires_grad_(True) for t in (query, key, value))
        path = kind
        if kind == "halo":
            state["path"] = None
            out = flex_attention(module, q, k, v, mask, scaling=scaling, sliding_window=window)[0]
            path = state["path"] or "sdpa_fallback"
        elif kind == "sdpa":
            out = sdpa_attention(module, q, k, v, mask, scaling=scaling, sliding_window=window)[0]
        else:
            groups = heads // k.shape[1]
            qf, kf, vf = q.float(), k.float().repeat_interleave(groups, 1), v.float().repeat_interleave(groups, 1)
            scores = (qf @ kf.transpose(-1, -2)) * (scaling if scaling is not None else q.shape[-1] ** -0.5)
            scores = scores.masked_fill(~mask.bool(), torch.finfo(torch.float32).min)
            out = (scores.softmax(-1) @ vf).transpose(1, 2)
            del scores
        grads = torch.autograd.grad(out, (q, k, v), upstream.to(out.dtype))
        return path, out.detach(), [g.detach() for g in grads]

    _, ref_out, ref_grads = through("fp32")
    keys_real = real  # keys and queries share the layout
    out = {}
    for kind in ("halo", "sdpa"):
        path, o, g = through(kind)

        def rel(x, y, rows):
            x, y = x.float()[rows], y.float()[rows]
            return round(((x - y).norm() / y.norm().clamp_min(1e-30)).item(), 6)

        out[kind] = {
            "path": path,
            "out": rel(o, ref_out, real),
            "dq": rel(g[0].transpose(1, 2), ref_grads[0].transpose(1, 2), real),
            "dk": rel(g[1].transpose(1, 2), ref_grads[1].transpose(1, 2), keys_real),
            "dv": rel(g[2].transpose(1, 2), ref_grads[2].transpose(1, 2), keys_real),
        }
    out["shape"] = {"q": list(query.shape), "k": list(key.shape), "window": window}
    return out


def _build_tiny_checkpoint(hub: str) -> str:
    """A composite Gemma 4 with the 26B's attention shapes (head_dim 256 sliding, 512 global, k_eq_v), a short window
    and a small MoE, saved with the real tokenizer; for a cheap dry run of the probe on any CUDA GPU."""
    import shutil

    import torch
    from huggingface_hub import snapshot_download
    from transformers import Gemma4Config, Gemma4ForConditionalGeneration

    tokenizer_dir = snapshot_download(
        MODEL,
        revision=REVISION,
        cache_dir=hub,
        token=False,
        allow_patterns=["tokenizer*", "chat_template.jinja", "config.json", "generation_config.json"],
    )
    text = {
        "vocab_size": 262144,
        "vocab_size_per_layer_input": 262144,
        "hidden_size": 128,
        "intermediate_size": 128,
        "num_hidden_layers": 4,
        "layer_types": ["sliding_attention"] * 3 + ["full_attention"],
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 256,
        "global_head_dim": 512,
        "num_global_key_value_heads": 1,
        "attention_k_eq_v": True,
        "sliding_window": 256,
        "enable_moe_block": True,
        "num_experts": 16,
        "top_k_experts": 4,
        "moe_intermediate_size": 32,
        "hidden_size_per_layer_input": 0,
        "num_kv_shared_layers": 0,
        "pad_token_id": 0,
        "use_bidirectional_attention": "vision",
        "max_position_embeddings": 8192,
    }
    vision = {
        "hidden_size": 32,
        "intermediate_size": 64,
        "num_hidden_layers": 1,
        "num_attention_heads": 2,
        "num_key_value_heads": 2,
        "head_dim": 16,
    }
    torch.manual_seed(0)
    model = Gemma4ForConditionalGeneration(Gemma4Config(text_config=text, vision_config=vision, audio_config=None))
    path = "/tmp/tiny-gemma4"
    shutil.rmtree(path, ignore_errors=True)
    model.to(torch.bfloat16).save_pretrained(path)
    for name in os.listdir(tokenizer_dir):
        if name.startswith("tokenizer") or name == "chat_template.jinja":
            shutil.copy(os.path.join(tokenizer_dir, name), path)
    return path


def _run(tiny: bool) -> str:
    import subprocess

    start = time.monotonic()
    try:
        Path("/proc/sys/net/ipv4/ip_local_port_range").write_text("32768 60999")
    except OSError as error:
        print(f"port range not written: {error}", flush=True)
    os.environ.update(
        {
            "HF_HOME": f"{CACHE}/hf",
            "HF_HUB_DISABLE_TELEMETRY": "1",
            "PYTHONDONTWRITEBYTECODE": "1",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "TOKENIZERS_PARALLELISM": "false",
        }
    )
    print(
        subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv"], capture_output=True, text=True
        ).stdout,
        flush=True,
    )
    try:
        result = _probe(tiny)
    except Exception:
        import traceback

        traceback.print_exc()
        raise
    result["container_wall_s"] = round(time.monotonic() - start, 1)
    print("RESULT_JSON " + json.dumps(result), flush=True)
    return json.dumps(result)


@app.function(
    image=image,
    gpu="B300:1",
    cpu=8,
    memory=98304,
    timeout=1500,
    startup_timeout=480,
    retries=0,
    max_containers=1,
    scaledown_window=2,
    volumes={CACHE: cache},
)
def parity() -> str:
    return _run(tiny=False)


@app.function(
    image=image,
    gpu="L40S:1",
    cpu=4,
    memory=32768,
    timeout=900,
    startup_timeout=480,
    retries=0,
    max_containers=1,
    scaledown_window=2,
    volumes={CACHE: cache},
)
def parity_tiny() -> str:
    return _run(tiny=True)


@app.local_entrypoint()
def main(tiny: bool = False) -> None:
    start = time.monotonic()
    result = json.loads(parity_tiny.remote() if tiny else parity.remote())
    result["client_wall_s"] = round(time.monotonic() - start, 1)
    target = OUT.with_name("gemma-reward-b300-parity-tiny.json") if tiny else OUT
    target.write_text(json.dumps(result, indent=1) + "\n")
    print(f"wrote {target}")
