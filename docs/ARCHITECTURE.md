# Architecture Overview

## End-to-end pipeline

```
 Raw text corpus
       │
       ▼
 ┌─────────────────┐
 │ data/prepare_    │  clean -> train/val/test split -> train BPE on
 │ data.py          │  TRAIN split only -> encode all splits to .bin
 └────────┬─────────┘
          ▼
 ┌─────────────────┐
 │ training/        │  random_batch() samples (x, y) windows ->
 │ train.py         │  AdamW + warmup/cosine LR + grad clip + AMP ->
 │ (PRETRAINING)    │  checkpoints/ckpt_stepN.pt
 └────────┬─────────┘
          ▼
 ┌─────────────────┐
 │ finetuning/       │  loss-masked chat-template SFT, optional LoRA
 │ sft_train.py      │  -> checkpoints/sft_model.pt
 │ (SFT)             │
 └────────┬─────────┘
          ▼
 ┌─────────────────┐      ┌──────────────────────┐
 │ rlhf/train_       │      │ rlhf/ppo_trainer.py  │
 │ reward_model.py   │ ───► │ (PPO + KL penalty     │ ──► aligned policy
 │ (reward model)    │      │  vs frozen SFT model) │
 └───────────────────┘      └──────────────────────┘
          │
          ▼
 ┌──────────────────────────────────────────────┐
 │ inference/generate.py: greedy / temperature /  │
 │ top-k / top-p / beam search / streaming, with  │
 │ KV-cache for O(T) incremental decoding         │
 └────────────────────────┬───────────────────────┘
                          ▼
 ┌──────────────────────────────────────────────┐
 │ safety/content_filter.py: pre-flight + output  │
 │ moderation wrapping every request              │
 └────────────────────────┬───────────────────────┘
                          ▼
 ┌──────────────────────────────────────────────┐
 │ deployment/serve.py (FastAPI) -> quantize.py /  │
 │ export_onnx.py for optimized serving            │
 └──────────────────────────────────────────────┘
```

## One Transformer block

```
        x  (B, T, n_embd)
        │
        ├─────────────────────┐
        ▼                     │ residual
   LayerNorm (ln_1)            │
        │                     │
   Causal Self-Attention       │
   (multi-head, masked)        │
        │                     │
        + ◄────────────────────┘
        │
        ├─────────────────────┐
        ▼                     │ residual
   LayerNorm (ln_2)            │
        │                     │
   Feed-Forward (Linear ->     │
   GELU -> Linear)             │
        │                     │
        + ◄────────────────────┘
        │
        ▼
        x'  (B, T, n_embd)   -> next block
```

## Multi-head causal self-attention, detailed

```
   x (B,T,C)
     │
  Linear (qkv_proj): C -> 3C
     │
   split into Q,K,V, each (B,T,C)
     │
   reshape each into (B, n_head, T, head_dim)
     │
   scores = Q @ K^T / sqrt(head_dim)        (B, n_head, T, T)
     │
   apply causal mask (upper triangle -> -inf)
     │
   softmax over last dim
     │
   weighted sum: attn @ V                    (B, n_head, T, head_dim)
     │
   concat heads -> (B, T, C)
     │
   Linear (out_proj): C -> C
     │
   output (B, T, C)
```

## Full model forward pass

```
 token ids (B, T)
       │
   token_embedding[ids] + position_embedding[0..T]
       │
   Dropout
       │
   ── n_layer x TransformerBlock ──
       │
   Final LayerNorm (ln_f)
       │
   Linear (lm_head, tied to token_embedding) : n_embd -> vocab_size
       │
   logits (B, T, vocab_size)
       │
   (training) cross_entropy(logits, shifted targets, ignore pad)
```

## RLHF system diagram

```
                 ┌─────────────────┐
   prompt ─────► │  Policy (SFT)    │ ─────► sampled completion
                 └────────┬─────────┘
                          │
            ┌─────────────┼─────────────┐
            ▼             ▼             ▼
   ┌────────────────┐ ┌──────────┐ ┌─────────────┐
   │ Reference model │ │  Value   │ │ Reward model │
   │ (frozen copy)   │ │  head    │ │  (frozen)    │
   └────────┬─────────┘ └────┬─────┘ └──────┬───────┘
            │ KL penalty      │ baseline      │ terminal reward
            ▼                ▼               ▼
        per-token reward = -β·KL + 1[last token]·R
                          │
                          ▼
              GAE advantages + returns
                          │
                          ▼
              PPO clipped objective
              + value loss + entropy bonus
                          │
                          ▼
              update Policy + Value head
```

## Code layout

```
llm-from-scratch/
├── model/            # config, embeddings, attention, transformer blocks, GPTModel
├── tokenizer/          # from-scratch byte-level BPE
├── data/               # corpus prep: clean, split, tokenize -> .bin shards
├── training/           # pretraining loop, dataset/dataloader, evaluation
├── inference/           # decoding strategies, streaming, KV-cache
├── finetuning/          # SFT dataset (chat template + loss masking), LoRA
├── rlhf/                # preference data, reward model, PPO trainer
├── safety/              # content filter, prompt-injection detection, moderation
├── deployment/          # FastAPI server, quantization, ONNX export
├── docs/                # this documentation set
└── checkpoints/         # saved model/optimizer state
```
