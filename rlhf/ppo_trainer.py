"""
rlhf/ppo_trainer.py
=====================
Proximal Policy Optimization (Schulman et al., 2017) for RLHF, following
the InstructGPT (Ouyang et al., 2022) recipe: treat the language model as
a policy pi_theta(token | context) acting in an environment where each
"episode" is generating one full completion for a prompt, and the
"reward" comes from the trained reward model (rlhf/reward_model.py) at
the end of the episode, penalized by a per-token KL divergence against a
frozen reference policy (the SFT model before RL) so the policy can't
drift arbitrarily far and "reward-hack" the reward model into gibberish.

Components implemented here
----------------------------
1. **Policy model**: the SFT GPT model -- generates completions.
2. **Value head**: a small linear head on top of the policy's hidden
   states, predicting the expected future return from each position
   (used to compute a low-variance advantage estimate via GAE).
3. **Reference model**: a frozen copy of the policy *before* any PPO
   updates this round, used only to compute the KL penalty.
4. **Reward model**: frozen, scores full completions (see reward_model.py).
5. **KL penalty**: r_total(t) = r_RM * 1[t == last token] - beta * KL(t),
   where KL(t) = log pi_theta(a_t|s_t) - log pi_ref(a_t|s_t) is an
   unbiased per-token estimate of the KL divergence (Schulman's
   "k1" estimator) added to the reward at every generated token, not
   just at the end. This is the standard InstructGPT trick: it
   regularizes the *whole trajectory*, not just the final output.
6. **Generalized Advantage Estimation (GAE)**: combines the per-token
   reward signal and the value function's predictions into a lower-
   variance advantage estimate than the raw Monte-Carlo return.
7. **PPO clipped surrogate objective**:
        L^CLIP = E[ min( ratio * A, clip(ratio, 1-eps, 1+eps) * A ) ]
   where ratio = pi_theta(a|s) / pi_theta_old(a|s). Clipping prevents
   any single update from moving the policy too far from the data it
   was collected with, which is what makes PPO stable without a hard
   trust-region constraint (unlike TRPO).
8. Value function loss (MSE against the GAE-computed returns) and an
   entropy bonus (encourages exploration / prevents premature collapse
   to a deterministic policy) are combined into the total loss.

This is a from-scratch, readable reference implementation -- production
RLHF systems (e.g. TRL, DeepSpeed-Chat) add rollout batching across many
GPUs, reward normalization/whitening, adaptive KL coefficients, and much
more, but the core algorithm here is the same one they all implement.
"""

import copy
import os
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from model.config import GPTConfig
from model.gpt_model import GPTModel
from inference.generate import GenerationConfig, generate


class ValueHead(nn.Module):
    """Small MLP that reads the policy's final hidden states and predicts
    a scalar value estimate at every token position."""

    def __init__(self, n_embd: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_embd, n_embd), nn.Tanh(), nn.Linear(n_embd, 1)
        )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.net(hidden_states).squeeze(-1)  # (B, T)


class PPOTrainer:
    def __init__(self, policy: GPTModel, reward_model: nn.Module, config: GPTConfig,
                 lr: float = 1e-5, kl_coef: float = 0.05, clip_eps: float = 0.2,
                 gamma: float = 1.0, gae_lambda: float = 0.95, vf_coef: float = 0.5,
                 entropy_coef: float = 0.01, device: str = "cpu"):
        self.policy = policy.to(device)
        self.ref_model = copy.deepcopy(policy).to(device)   # frozen reference for KL
        for p in self.ref_model.parameters():
            p.requires_grad = False
        self.value_head = ValueHead(config.n_embd).to(device)
        self.reward_model = reward_model.to(device).eval()
        for p in self.reward_model.parameters():
            p.requires_grad = False

        self.optimizer = torch.optim.AdamW(
            list(self.policy.parameters()) + list(self.value_head.parameters()), lr=lr
        )
        self.kl_coef = kl_coef
        self.clip_eps = clip_eps
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.vf_coef = vf_coef
        self.entropy_coef = entropy_coef
        self.device = device
        self.config = config

    # ------------------------------------------------------------------
    def _logits_and_hidden(self, model: GPTModel, idx: torch.Tensor):
        """Forward pass returning both LM logits and pre-head hidden
        states (needed by the value head)."""
        x = model.embeddings(idx)
        for block in model.blocks:
            x, _ = block(x)
        x = model.ln_f(x)
        logits = model.lm_head(x)
        return logits, x

    def _log_probs(self, logits: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        log_probs = F.log_softmax(logits, dim=-1)
        return torch.gather(log_probs, -1, actions.unsqueeze(-1)).squeeze(-1)

    # ------------------------------------------------------------------
    def rollout(self, prompts: torch.Tensor, max_new_tokens: int = 20):
        """Generate completions for a batch of prompts under the CURRENT
        policy (sampling), and score them with the reward model. Returns
        everything needed for a PPO update."""
        gen_cfg = GenerationConfig(max_new_tokens=max_new_tokens, do_sample=True, top_k=40)
        full_seqs = generate(self.policy, prompts, gen_cfg)   # (B, T_full)

        with torch.no_grad():
            reward_scores = self.reward_model(full_seqs)      # (B,) -- terminal reward only

        return full_seqs, reward_scores

    def compute_advantages(self, rewards_per_token: torch.Tensor, values: torch.Tensor):
        """Generalized Advantage Estimation (Schulman et al., 2015).
        rewards_per_token, values: (B, T)
        """
        B, T = rewards_per_token.shape
        advantages = torch.zeros_like(rewards_per_token)
        last_gae = torch.zeros(B, device=rewards_per_token.device)
        for t in reversed(range(T)):
            next_value = values[:, t + 1] if t + 1 < T else torch.zeros(B, device=values.device)
            delta = rewards_per_token[:, t] + self.gamma * next_value - values[:, t]
            last_gae = delta + self.gamma * self.gae_lambda * last_gae
            advantages[:, t] = last_gae
        returns = advantages + values
        return advantages, returns

    def ppo_step(self, prompts: torch.Tensor, max_new_tokens: int = 20, ppo_epochs: int = 4):
        full_seqs, terminal_rewards = self.rollout(prompts, max_new_tokens)
        B, T = full_seqs.shape
        prompt_len = prompts.size(1)

        with torch.no_grad():
            old_logits, hidden = self._logits_and_hidden(self.policy, full_seqs)
            old_log_probs = self._log_probs(old_logits[:, :-1], full_seqs[:, 1:])
            ref_logits, _ = self._logits_and_hidden(self.ref_model, full_seqs)
            ref_log_probs = self._log_probs(ref_logits[:, :-1], full_seqs[:, 1:])
            old_values = self.value_head(hidden)[:, :-1]

            # Per-token KL estimate (k1 estimator: log pi_theta - log pi_ref),
            # subtracted from reward at EVERY generated token (only in the
            # completion region, not the original prompt).
            kl_per_token = old_log_probs - ref_log_probs   # (B, T-1)
            rewards_per_token = -self.kl_coef * kl_per_token
            # add the terminal (reward-model) reward only at the final position
            rewards_per_token[:, -1] += terminal_rewards
            # zero out reward/advantage signal over the prompt region (we only
            # credit/penalize tokens the policy actually generated)
            mask = torch.zeros_like(rewards_per_token)
            mask[:, prompt_len - 1:] = 1.0
            rewards_per_token = rewards_per_token * mask

            advantages, returns = self.compute_advantages(rewards_per_token, old_values)
            advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        stats = {}
        for _ in range(ppo_epochs):
            logits, hidden = self._logits_and_hidden(self.policy, full_seqs)
            log_probs = self._log_probs(logits[:, :-1], full_seqs[:, 1:])
            values = self.value_head(hidden)[:, :-1]

            ratio = torch.exp(log_probs - old_log_probs.detach())
            unclipped = ratio * advantages
            clipped = torch.clamp(ratio, 1 - self.clip_eps, 1 + self.clip_eps) * advantages
            policy_loss = -torch.min(unclipped, clipped).mean()

            value_loss = F.mse_loss(values, returns.detach())

            probs = F.softmax(logits[:, :-1], dim=-1)
            entropy = -(probs * torch.log(probs + 1e-8)).sum(-1).mean()

            loss = policy_loss + self.vf_coef * value_loss - self.entropy_coef * entropy

            self.optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                list(self.policy.parameters()) + list(self.value_head.parameters()), 1.0
            )
            self.optimizer.step()

            stats = {
                "policy_loss": policy_loss.item(),
                "value_loss": value_loss.item(),
                "entropy": entropy.item(),
                "mean_kl": kl_per_token.mean().item(),
                "mean_reward": terminal_rewards.mean().item(),
            }
        return stats
