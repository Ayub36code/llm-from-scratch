"""
model/embeddings.py
====================
Input representation for the Transformer:

    h_0 = TokenEmbedding(x) + PositionalEmbedding(positions)

Two embedding tables are learned jointly with the rest of the network:
  - Token embedding: vocab_size x n_embd. Row i is the dense vector for
    token id i. Looking it up is equivalent to one-hot(x) @ W_token.
  - Positional embedding: block_size x n_embd (learned, GPT-2 style —
    as opposed to the fixed sin/cos scheme from the original "Attention
    Is All You Need" paper). Row p encodes "this token is at sequence
    position p", which is what lets a Transformer (otherwise permutation-
    invariant, since self-attention has no notion of order) understand
    word order.

Initialization
---------------
Following GPT-2 (Radford et al., 2019), embedding weights are initialized
from N(0, 0.02^2) — a small Gaussian. This keeps the variance of the
residual stream stable at the start of training (and is small enough that
LayerNorm at the input of the first block does not immediately saturate).
"""

import torch
import torch.nn as nn

from model.config import GPTConfig


class GPTEmbeddings(nn.Module):
    def __init__(self, config: GPTConfig):
        super().__init__()
        self.config = config
        self.token_embedding = nn.Embedding(config.vocab_size, config.n_embd)
        self.position_embedding = nn.Embedding(config.block_size, config.n_embd)
        self.dropout = nn.Dropout(config.dropout)

        self._init_weights()

    def _init_weights(self):
        nn.init.normal_(self.token_embedding.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.position_embedding.weight, mean=0.0, std=0.02)

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        """
        idx: (batch, seq_len) integer token ids
        returns: (batch, seq_len, n_embd) input representation h_0
        """
        B, T = idx.shape
        assert T <= self.config.block_size, (
            f"Sequence length {T} exceeds block_size {self.config.block_size}"
        )
        positions = torch.arange(T, device=idx.device).unsqueeze(0)  # (1, T)

        tok_emb = self.token_embedding(idx)          # (B, T, n_embd)
        pos_emb = self.position_embedding(positions)  # (1, T, n_embd) -> broadcasts over B

        return self.dropout(tok_emb + pos_emb)
