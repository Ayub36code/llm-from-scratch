"""
finetuning/lora.py
===================
Parameter-Efficient Fine-Tuning via LoRA (Hu et al., 2021), implemented
from scratch.

Idea
----
Full fine-tuning updates every weight matrix W (d_out x d_in) directly,
which means storing/optimizing a full-size gradient and Adam state for
every parameter -- expensive for large models. LoRA instead freezes the
pretrained W and learns a *low-rank* update on top of it:

    W' x = W x + (alpha / r) * B A x

where A is (r x d_in), B is (d_out x r), and r << min(d_in, d_out) is the
"rank" (e.g. 4-64). Only A and B are trained; W stays frozen. Since
r is small, A and B together have orders of magnitude fewer parameters
than W, drastically cutting trainable-parameter count, optimizer memory,
and (with frozen base weights) gradient memory for W itself.

Initialization: A ~ N(0, std^2), B = 0. This makes the LoRA term
B @ A @ x = 0 at the start of training, so the adapted model is
*identical* to the pretrained model before any fine-tuning steps happen
-- training then smoothly steers away from the frozen base behavior.

This module provides:
  - LoRALinear: a drop-in replacement for nn.Linear with an injected
    low-rank adapter.
  - apply_lora_to_model(): walks a GPTModel and replaces the attention
    Q/K/V/output projections (and optionally the FFN) with LoRALinear
    wrappers that reuse the existing pretrained weights.
  - mark_only_lora_as_trainable(): freezes every parameter except the
    LoRA A/B matrices (and optionally biases), so the optimizer only
    ever updates a small fraction of total parameters.
"""

import math
from typing import List

import torch
import torch.nn as nn


class LoRALinear(nn.Module):
    """Wraps a frozen nn.Linear and adds a trainable low-rank adapter."""

    def __init__(self, base_linear: nn.Linear, r: int = 8, alpha: int = 16, dropout: float = 0.0):
        super().__init__()
        self.base = base_linear
        for p in self.base.parameters():
            p.requires_grad = False

        d_out, d_in = base_linear.weight.shape
        self.r = r
        self.scaling = alpha / r

        self.lora_A = nn.Parameter(torch.zeros(r, d_in))
        self.lora_B = nn.Parameter(torch.zeros(d_out, r))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B)   # B=0 -> adapter starts as a no-op

        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = self.base(x)
        lora_out = self.dropout(x) @ self.lora_A.T @ self.lora_B.T
        return base_out + self.scaling * lora_out

    def merge_into_base(self):
        """Fold the learned LoRA update directly into `base.weight`, so the
        model can be saved/served as an ordinary dense model with zero
        inference overhead (useful once fine-tuning is done)."""
        with torch.no_grad():
            delta = self.scaling * (self.lora_B @ self.lora_A)
            self.base.weight += delta.to(self.base.weight.dtype)


def apply_lora_to_model(model: nn.Module, r: int = 8, alpha: int = 16,
                         dropout: float = 0.05,
                         target_modules: List[str] = ("qkv_proj", "out_proj")) -> nn.Module:
    """Recursively replace target nn.Linear submodules with LoRALinear."""
    for name, module in model.named_children():
        if isinstance(module, nn.Linear) and any(t in name for t in target_modules):
            setattr(model, name, LoRALinear(module, r=r, alpha=alpha, dropout=dropout))
        else:
            apply_lora_to_model(module, r, alpha, dropout, target_modules)
    return model


def mark_only_lora_as_trainable(model: nn.Module, train_bias: bool = False):
    for name, p in model.named_parameters():
        if "lora_" in name:
            p.requires_grad = True
        elif train_bias and "bias" in name:
            p.requires_grad = True
        else:
            p.requires_grad = False


def count_trainable_parameters(model: nn.Module):
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    return trainable, total


if __name__ == "__main__":
    import os, sys
    sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from model.config import GPTConfig
    from model.gpt_model import GPTModel

    cfg = GPTConfig(vocab_size=2000, block_size=64, n_layer=4, n_head=4, n_embd=128)
    model = GPTModel(cfg)
    trainable, total = count_trainable_parameters(model)
    print(f"Before LoRA: {trainable}/{total} trainable ({100 * trainable / total:.1f}%)")

    apply_lora_to_model(model, r=4, alpha=8)
    mark_only_lora_as_trainable(model)
    trainable, total = count_trainable_parameters(model)
    print(f"After LoRA:  {trainable}/{total} trainable ({100 * trainable / total:.2f}%)")

    x = torch.randint(0, cfg.vocab_size, (2, 16))
    logits, loss, _ = model(x, targets=x)
    loss.backward()
    print("Forward+backward OK with LoRA, loss =", loss.item())
