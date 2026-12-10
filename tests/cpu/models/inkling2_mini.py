"""A tiny Inkling-2-Mini with attention LoRA, its EP layers at one rank and reentrant checkpointing, and its training
step: the model the compiled-layer and recompute-budget tests train."""

import torch
from peft import LoraConfig, get_peft_model

from halo.distributed.expert_parallel.parallelize import apply_ep_layers
from tests.common.inkling2 import excite_messages
from tests.common.parallelism import single_process_ep_config
from tests.common.tiny_models import TINY_MOE_FAMILIES, tiny_family_model

TARGETS = r".*layers\.\d+\.self_attn\.(q_proj|k_proj|v_proj|relative_position_bias|o_proj)\.linear"


def tiny_mini_with_lora():
    torch.manual_seed(0)
    model = tiny_family_model(TINY_MOE_FAMILIES["inkling2_loop_text"])
    excite_messages(model)
    apply_ep_layers(model, single_process_ep_config())
    model.requires_grad_(False)
    model = get_peft_model(model, LoraConfig(r=4, lora_alpha=8, target_modules=TARGETS))
    for name, param in model.named_parameters():
        if "lora_B" in name:
            torch.nn.init.normal_(param, std=0.05)
    model.train()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": True})
    model.enable_input_require_grads()
    return model


def train_step(model, **inputs) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """The step's loss and every parameter gradient."""
    model.zero_grad(set_to_none=True)
    loss = model(**inputs).loss
    loss.backward()
    return loss.detach(), {name: p.grad.clone() for name, p in model.named_parameters() if p.grad is not None}
