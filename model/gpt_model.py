"""
model/gpt_model.py
===================
Assembles embeddings + stacked transformer blocks + final LM head into
the full GPT architecture.

One transformer block (GPT-2 style, "pre-norm"):

    x = x + Attention(LayerNorm(x))
    x = x + FeedForward(LayerNorm(x))

Design notes
------------
- **Pre-norm vs post-norm**: the original Transformer paper applies
  LayerNorm *after* the residual add ("post-norm"). GPT-2 and nearly all
  modern LLMs apply it *before* the sub-layer instead ("pre-norm")
  because it keeps gradients well-scaled through very deep stacks —
  post-norm is prone to vanishing/exploding gradients past ~12 layers
  unless you add learning-rate warmup tricks. Pre-norm trains stably
  without those tricks.
- **Residual connections** (x = x + sublayer(x)) let gradients flow
  directly from the output back to every layer (identity shortcut),
  which is what makes it possible to stack dozens of layers at all.
- **Feed-forward network**: a position-wise 2-layer MLP that expands to
  `ffn_mult * n_embd` (4x, as in GPT-2) and back down, with a GELU
  nonlinearity. Attention mixes information *across* positions; the FFN
  processes *each* position independently, giving the model extra
  per-token nonlinear capacity.
- **Weight tying**: the LM head's weight matrix is tied to (shares
  memory with) the token embedding matrix. Both matrices implement a
  "compatibility map" between tokens and the n_embd vector space, so
  this saves vocab_size * n_embd parameters and is standard since GPT-2.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from model.config import GPTConfig
from model.embeddings import GPTEmbeddings
from model.attention import CausalSelfAttention


class FeedForward(nn.Module):
    """Position-wise MLP: Linear -> GELU -> Linear, with dropout."""

    def __init__(self, config: GPTConfig):
        super().__init__()
        hidden = config.ffn_mult * config.n_embd
        self.fc_in = nn.Linear(config.n_embd, hidden, bias=config.bias)
        self.act = nn.GELU()
        self.fc_out = nn.Linear(hidden, config.n_embd, bias=config.bias)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x):
        return self.dropout(self.fc_out(self.act(self.fc_in(x))))


class TransformerBlock(nn.Module):
    def __init__(self, config: GPTConfig):
        super().__init__()
        self.ln_1 = nn.LayerNorm(config.n_embd, bias=config.bias)
        self.attn = CausalSelfAttention(config)
        self.ln_2 = nn.LayerNorm(config.n_embd, bias=config.bias)
        self.ffn = FeedForward(config)

    def forward(self, x, kv_cache=None, use_cache=False):
        attn_out, new_cache = self.attn(self.ln_1(x), key_value_cache=kv_cache, use_cache=use_cache)
        x = x + attn_out                 # residual connection 1
        x = x + self.ffn(self.ln_2(x))   # residual connection 2
        return x, new_cache


class GPTModel(nn.Module):
    """
    Full GPT-style decoder-only Transformer language model.

    Forward pass:
        idx (B, T) tokens
          -> embeddings (B, T, C)
          -> n_layer x TransformerBlock
          -> final LayerNorm
          -> LM head (Linear, tied to token embedding) -> logits (B, T, vocab_size)
    """

    def __init__(self, config: GPTConfig):
        super().__init__()
        self.config = config

        self.embeddings = GPTEmbeddings(config)
        self.blocks = nn.ModuleList([TransformerBlock(config) for _ in range(config.n_layer)])
        self.ln_f = nn.LayerNorm(config.n_embd, bias=config.bias)
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)

        # Weight tying: LM head shares weights with the token embedding table.
        self.lm_head.weight = self.embeddings.token_embedding.weight

        self.apply(self._init_weights)
        # GPT-2 paper: scale down residual-branch output projections by
        # 1/sqrt(2*n_layer) so that the variance of the residual stream
        # doesn't grow linearly with depth (each of the n_layer blocks
        # adds two residual contributions, hence the factor of 2).
        for name, p in self.named_parameters():
            if name.endswith("out_proj.weight") or name.endswith("fc_out.weight"):
                nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * config.n_layer))

        n_params = sum(p.numel() for p in self.parameters())
        print(f"GPTModel initialized: {n_params / 1e6:.2f}M parameters "
              f"({config.n_layer} layers, {config.n_head} heads, {config.n_embd} dim)")

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.LayerNorm):
            if module.bias is not None:
                nn.init.zeros_(module.bias)
            nn.init.ones_(module.weight)

    def num_parameters(self, non_embedding=True):
        n = sum(p.numel() for p in self.parameters())
        if non_embedding:
            n -= self.embeddings.position_embedding.weight.numel()
        return n

    def forward(self, idx: torch.Tensor, targets: torch.Tensor = None,
                kv_caches=None, use_cache: bool = False):
        """
        idx: (B, T) input token ids
        targets: optional (B, T) target token ids for teacher-forced
                 next-token-prediction loss (targets[i] should be idx
                 shifted left by one position -- see training/dataset.py)
        kv_caches: optional list of per-layer (k, v) caches for fast
                   incremental decoding (see inference/generate.py)
        returns: logits (B, T, vocab_size), loss (scalar or None), new_caches
        """
        x = self.embeddings(idx)

        new_caches = [] if use_cache else None
        for i, block in enumerate(self.blocks):
            layer_cache = kv_caches[i] if kv_caches is not None else None
            x, new_cache = block(x, kv_cache=layer_cache, use_cache=use_cache)
            if use_cache:
                new_caches.append(new_cache)

        x = self.ln_f(x)
        logits = self.lm_head(x)   # (B, T, vocab_size)

        loss = None
        if targets is not None:
            # Cross-entropy over the vocabulary at every position
            # (teacher forcing: the ground-truth previous tokens are fed
            # in regardless of what the model would have predicted).
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)),
                targets.view(-1),
                ignore_index=self.config.pad_token_id,  # don't penalize padding
            )
        return logits, loss, new_caches

    @torch.no_grad()
    def estimate_flops_per_token(self):
        """Rough compute-optimal FLOPs/token estimate (~6N for fwd+bwd,
        following Kaplan et al. / Chinchilla scaling-law conventions),
        used by docs/HARDWARE.md cost estimates."""
        N = self.num_parameters()
        return 6 * N
