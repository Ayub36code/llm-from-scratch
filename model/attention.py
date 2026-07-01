"""
model/attention.py
===================
Multi-head causal self-attention — the core mechanism that lets every
position in the sequence gather information from earlier positions.

Scaled dot-product attention (Vaswani et al., 2017):

    Attention(Q, K, V) = softmax( Q K^T / sqrt(d_k) + mask ) V

Why it works (see docs/MATH.md for the full derivation):
  - Q K^T computes a similarity score between every pair of positions:
    how much should position i "attend to" position j.
  - Dividing by sqrt(d_k) keeps the logits' variance ~O(1) regardless of
    head dimension, so softmax doesn't saturate into a near one-hot
    distribution for large d_k (which would kill gradients).
  - softmax turns scores into a probability distribution over positions.
  - Multiplying by V gathers a weighted average of value vectors — i.e.
    each position constructs a new representation as a learned mixture
    of other positions' content.

Multi-head: instead of one attention computation over the full n_embd
dimension, we split into n_head independent, lower-dimensional attention
computations (each of size head_dim = n_embd / n_head) running in
parallel, then concatenate. This lets the model attend to different kinds
of relationships (syntax, coreference, recency, ...) simultaneously.

Causal masking: for autoregressive (next-token-prediction) language
modeling, position i must never see positions > i, or the model could
"cheat" by looking at the future token it's supposed to predict. We
enforce this with an upper-triangular mask filled with -inf before the
softmax, so attention weight to future positions is forced to exactly 0.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from model.config import GPTConfig


class CausalSelfAttention(nn.Module):
    def __init__(self, config: GPTConfig):
        super().__init__()
        self.config = config
        self.n_head = config.n_head
        self.head_dim = config.head_dim

        # Combined QKV projection (one matmul instead of three -> faster)
        self.qkv_proj = nn.Linear(config.n_embd, 3 * config.n_embd, bias=config.bias)
        # Output projection after concatenating heads
        self.out_proj = nn.Linear(config.n_embd, config.n_embd, bias=config.bias)

        self.attn_dropout = nn.Dropout(config.dropout)
        self.resid_dropout = nn.Dropout(config.dropout)

        # Precompute the causal mask once; (1, 1, block_size, block_size)
        # so it broadcasts over (batch, heads, T, T).
        mask = torch.tril(torch.ones(config.block_size, config.block_size))
        self.register_buffer("causal_mask", mask.view(1, 1, config.block_size, config.block_size))

        # Use PyTorch's fused, memory-efficient kernel (Flash-Attention-like)
        # when available; otherwise fall back to the explicit math below.
        self.use_flash = hasattr(F, "scaled_dot_product_attention")

    def forward(self, x: torch.Tensor, key_value_cache=None, use_cache: bool = False):
        """
        x: (B, T, n_embd)
        key_value_cache: optional (k, v) from previous decoding steps, each
            of shape (B, n_head, T_past, head_dim) -- used for fast
            autoregressive generation so we don't recompute K/V for tokens
            already processed (see inference/generate.py).
        """
        B, T, C = x.shape

        qkv = self.qkv_proj(x)                                   # (B, T, 3C)
        q, k, v = qkv.split(self.config.n_embd, dim=2)
        # reshape to (B, n_head, T, head_dim)
        q = q.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_head, self.head_dim).transpose(1, 2)

        if key_value_cache is not None:
            past_k, past_v = key_value_cache
            k = torch.cat([past_k, k], dim=2)
            v = torch.cat([past_v, v], dim=2)
        new_cache = (k, v) if use_cache else None

        if self.use_flash:
            # torch's fused SDPA kernel implements the same math as below
            # (flash-attention algorithm when supported by the device),
            # but tiles the computation so the full (T, T) score matrix is
            # never materialized in memory -> O(T) memory instead of O(T^2).
            is_causal = key_value_cache is None  # only causal on the first/full pass
            attn_mask = None
            if key_value_cache is not None and T > 1:
                # Prompt-processing chunk during cached generation still
                # needs the causal sub-mask.
                Tk = k.size(2)
                attn_mask = torch.zeros(T, Tk, device=x.device, dtype=x.dtype)
                attn_mask = torch.where(
                    torch.arange(Tk, device=x.device)[None, :]
                    <= (torch.arange(T, device=x.device)[:, None] + (Tk - T)),
                    attn_mask, torch.full_like(attn_mask, float("-inf")),
                )
            y = F.scaled_dot_product_attention(
                q, k, v,
                attn_mask=attn_mask,
                dropout_p=self.config.dropout if self.training else 0.0,
                is_causal=is_causal,
            )
        else:
            # ---- Explicit scaled dot-product attention (reference impl) ----
            att = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)   # (B, nh, T, Tk)
            Tk = k.size(2)
            causal = self.causal_mask[:, :, Tk - T:Tk, :Tk]
            att = att.masked_fill(causal == 0, float("-inf"))
            att = F.softmax(att, dim=-1)
            att = self.attn_dropout(att)
            y = att @ v                                                  # (B, nh, T, head_dim)

        y = y.transpose(1, 2).contiguous().view(B, T, C)   # concat heads -> (B, T, C)
        y = self.resid_dropout(self.out_proj(y))
        return y, new_cache
