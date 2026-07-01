"""
config.py
=========
Central configuration for the GPT-style model. Keeping every shape-defining
hyperparameter in one dataclass means every other module (embeddings,
attention, training, inference) reads from a single source of truth.

The defaults below describe a small but fully real Transformer
("GPT-tiny", ~ a few million params) that trains in minutes on CPU and is
used throughout this repo to prove every pipeline stage actually runs
end-to-end. The docs/HYPERPARAMETERS.md file gives recommended configs for
GPT-2-small / medium / large / XL scale if you have GPUs available.
"""

from dataclasses import dataclass


@dataclass
class GPTConfig:
    # ---- Vocabulary / sequence ----
    vocab_size: int = 2000        # set after BPE tokenizer training
    block_size: int = 256         # max context length (n_ctx)

    # ---- Architecture ----
    n_layer: int = 6              # number of stacked transformer blocks
    n_head: int = 6               # number of attention heads
    n_embd: int = 192             # embedding / residual stream dimension
    ffn_mult: int = 4             # feed-forward hidden dim = ffn_mult * n_embd
    dropout: float = 0.1
    bias: bool = True             # use bias terms in Linear/LayerNorm

    # ---- Special tokens (filled in by tokenizer, kept here for convenience) ----
    bos_token_id: int = 0
    eos_token_id: int = 1
    pad_token_id: int = 2
    unk_token_id: int = 3

    def __post_init__(self):
        assert self.n_embd % self.n_head == 0, "n_embd must be divisible by n_head"

    @property
    def head_dim(self) -> int:
        return self.n_embd // self.n_head
