# Hyperparameter Recommendations

## This repo's default ("GPT-tiny", demo/CI scale)

Used throughout this repo so every stage runs in minutes on a CPU.

| param | value |
|---|---|
| vocab_size | 2,000 |
| block_size (context) | 128-256 |
| n_layer | 4-6 |
| n_head | 4-6 |
| n_embd | 128-192 |
| ffn_mult | 4 |
| dropout | 0.1 |
| batch_size | 32 |
| max_lr | 3e-4 |
| warmup_steps | ~10% of max_steps |
| weight_decay | 0.1 |
| grad_clip | 1.0 |
| betas (AdamW) | (0.9, 0.95) |

## GPT-2-small scale (~124M params)

| param | value |
|---|---|
| vocab_size | 50,257 (GPT-2 BPE) |
| block_size | 1024 |
| n_layer | 12 |
| n_head | 12 |
| n_embd | 768 |
| batch_size (effective, via grad accumulation) | 0.5M tokens |
| max_lr | 6e-4 |
| warmup_steps | ~2,000 |
| weight_decay | 0.1 |
| betas | (0.9, 0.95) |
| grad_clip | 1.0 |

## GPT-2-medium (~350M) / large (~774M) / XL (~1.5B)

Scale `n_layer`/`n_head`/`n_embd` up (24/16/1024, 36/20/1280, 48/25/1600
respectively, following GPT-2's published configs) while keeping
`block_size=1024`. As model size grows:
- **Lower max_lr** roughly as `~ sqrt(n_embd_small / n_embd_large) * lr_small`
  (empirically smaller LRs needed for larger/deeper models to avoid
  instability); GPT-3's published LRs go from 6e-4 (125M) down to 6e-5
  (175B) — see the GPT-3 paper's Table 2.1 for the full schedule.
- **Increase warmup steps** proportionally (larger models are more
  sensitive to early instability).
- **Add more regularization carefully** — at these scales, with internet-
  scale data, models are usually *underfit* relative to available data
  (compute-bound, not data-bound, per Chinchilla scaling laws below), so
  dropout is sometimes reduced or removed entirely for single-epoch
  large-corpus pretraining.

## Chinchilla-optimal compute allocation

Hoffmann et al. (2022) found that for a fixed training compute budget
`C`, loss is minimized when model size `N` and training tokens `D` are
scaled together as roughly `N ∝ C^0.5` and `D ∝ C^0.5` (NOT spending the
whole budget on a bigger model with the same data, which was the earlier
GPT-3-era assumption). A widely used rule of thumb: train on
**~20 tokens per parameter** for compute-optimal allocation (e.g. a 1B
param model wants ~20B training tokens). If you have substantially more
data available than this ratio calls for, multiple epochs of overtraining
a smaller model can still be worthwhile for *inference*-cost reasons even
if it's not training-compute-optimal.

## Fine-tuning (SFT) hyperparameters

| param | typical range |
|---|---|
| learning rate | 1e-5 to 5e-5 (full fine-tune); 1e-4 to 3e-4 (LoRA) |
| epochs | 1-3 (instruction data is easy to overfit past this) |
| batch size | as large as memory allows; use grad accumulation |
| LoRA rank (r) | 4-64 (8-16 is a common default) |
| LoRA alpha | typically `2 * r` |
| LoRA target modules | attention Q/K/V/O projections at minimum; add FFN for harder tasks |
| warmup | short (~3-5% of steps) — model is already well-initialized |

## RLHF / PPO hyperparameters

| param | typical range | notes |
|---|---|---|
| KL coefficient (β) | 0.01 - 0.2 | higher = more conservative, less reward-hacking risk, less alignment progress per step |
| PPO clip ε | 0.1 - 0.3 | InstructGPT used 0.2 |
| PPO epochs per rollout batch | 1-4 | too many risks overfitting to a stale rollout |
| value loss coefficient | 0.1 - 1.0 | |
| entropy bonus coefficient | 0.0 - 0.02 | helps prevent premature mode collapse |
| reward model LR | 1e-6 to 5e-5 | typically much smaller than the policy LR |
| GAE lambda | 0.9 - 0.99 | |
| rollout batch size | as large as throughput allows | RLHF is sample-inefficient; bigger batches = more stable gradient estimates |

## General tuning advice

- **If loss diverges/spikes**: lower `max_lr`, increase `warmup_steps`,
  check `grad_clip` is actually being applied, check for a data bug
  (e.g. an extremely long/degenerate sequence).
- **If loss plateaus too early**: check the LR isn't decaying too fast
  (cosine schedule with too few `max_steps` flooring it), check model
  isn't too small for the data, check dropout isn't too high.
- **If train loss << val loss (overfitting)**: more data, more dropout/
  weight decay, fewer epochs, or a smaller model.
- **If train loss ≈ val loss but both are high (underfitting)**: bigger
  model, more training steps, higher LR, less regularization.
