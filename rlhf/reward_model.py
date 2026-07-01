"""
rlhf/reward_model.py
======================
Reward model: the same GPT transformer backbone (typically initialized
from the SFT checkpoint, so it already "speaks the same language" as the
policy) with the LM head replaced by a scalar regression head that reads
out a single reward value from the final token's hidden state.

    r_theta(prompt, completion) = Linear(LayerNorm(h_T))   # scalar

Training objective: pairwise logistic / Bradley-Terry loss (Christiano et
al., 2017):

    L = -log( sigmoid( r(chosen) - r(rejected) ) )

This is exactly logistic regression on the *difference* of the two
scores -- it pushes r(chosen) to be larger than r(rejected), without
ever needing an absolute reward scale (only relative ordering matters,
which matches what pairwise human preference data actually contains).
"""

import math
import os
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from model.config import GPTConfig
from model.gpt_model import GPTModel


class RewardModel(nn.Module):
    def __init__(self, config: GPTConfig, pretrained_state_dict=None):
        super().__init__()
        self.config = config
        self.backbone = GPTModel(config)
        if pretrained_state_dict is not None:
            self.backbone.load_state_dict(pretrained_state_dict)

        # Replace the LM head with a scalar reward head reading the
        # final-layer hidden state at the LAST non-pad token position.
        self.backbone.lm_head = nn.Identity()  # disable original tied LM head
        self.reward_head = nn.Linear(config.n_embd, 1, bias=True)
        nn.init.normal_(self.reward_head.weight, std=0.02)
        nn.init.zeros_(self.reward_head.bias)

    def _hidden_states(self, idx: torch.Tensor) -> torch.Tensor:
        """Run the backbone up to ln_f, bypassing the (disabled) LM head."""
        x = self.backbone.embeddings(idx)
        for block in self.backbone.blocks:
            x, _ = block(x)
        x = self.backbone.ln_f(x)
        return x  # (B, T, n_embd)

    def forward(self, idx: torch.Tensor, attention_mask: torch.Tensor = None) -> torch.Tensor:
        """
        idx: (B, T) token ids (prompt + completion, right-padded)
        attention_mask: (B, T) 1 for real tokens, 0 for padding -- used to
                        find the index of the last real token per sequence.
        returns: (B,) scalar reward per sequence.
        """
        B, T = idx.shape
        hidden = self._hidden_states(idx)  # (B, T, C)

        if attention_mask is None:
            attention_mask = (idx != self.config.pad_token_id).long()
        last_idx = attention_mask.sum(dim=1) - 1   # index of last real token, per example
        last_idx = last_idx.clamp(min=0)
        batch_idx = torch.arange(B, device=idx.device)
        last_hidden = hidden[batch_idx, last_idx]   # (B, C)

        reward = self.reward_head(last_hidden).squeeze(-1)  # (B,)
        return reward


def pairwise_reward_loss(reward_model: RewardModel, chosen_ids: torch.Tensor, rejected_ids: torch.Tensor):
    r_chosen = reward_model(chosen_ids)
    r_rejected = reward_model(rejected_ids)
    # Bradley-Terry / pairwise logistic loss
    loss = -F.logsigmoid(r_chosen - r_rejected).mean()
    accuracy = (r_chosen > r_rejected).float().mean()
    return loss, accuracy, r_chosen.mean().item(), r_rejected.mean().item()
