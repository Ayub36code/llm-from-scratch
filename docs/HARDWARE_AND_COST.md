# Hardware Requirements & Cost Estimates

All cost figures are rough, order-of-magnitude estimates for planning
purposes (cloud GPU pricing fluctuates) — always get current quotes
before committing budget.

## Compute-cost formula

The standard approximation (Kaplan et al., 2020) for training FLOPs is:

```
C ≈ 6 · N · D
```

where `N` = non-embedding parameter count, `D` = training tokens, and the
factor of 6 accounts for ~2N FLOPs per token for the forward pass and
~4N for backward (roughly double the forward cost). This repo's
`GPTModel.estimate_flops_per_token()` implements the `6N` per-token half
of this formula.

Given a GPU's achievable FLOPs/s (real-world, accounting for ~30-50%
utilization of peak FLOPs in practice, not the marketing peak number),
training wall-clock time ≈ `C / (achievable_FLOPs_per_s)`.

## This repo's demo model (~1M params, TinyShakespeare)

- Hardware used: 1 CPU core, no GPU.
- 300 training steps, batch_size=32, block_size=128 → ~1.2M tokens seen.
- Wall-clock: ~3-4 minutes on a single CPU core.
- This scale is meant for *validating the pipeline*, not for producing a
  useful language model — treat it as a unit test, not a product.

## GPT-2-small (124M params) from scratch

- **Minimum viable**: 1x consumer GPU with ≥12GB VRAM (e.g. RTX 3060/4070),
  several days of training on a few billion tokens, for a "works, not
  great" result.
- **Reasonable**: 8x A100 (40GB) for ~4 days on ~10B tokens (~Chinchilla-
  ratio data for this size) reproduces roughly GPT-2-small quality.
- **Cloud cost estimate**: 8x A100 at ~$2/GPU-hr (reserved/spot pricing
  varies widely) x 96 hours ≈ **$1,500-3,000**.

## GPT-2-XL scale (1.5B params)

- ~30B tokens (Chinchilla-ratio), `C ≈ 6 × 1.5e9 × 3e10 ≈ 2.7e20` FLOPs.
- On 8x A100 (40GB, ~150 TFLOP/s achievable bf16 each → ~1.2 PFLOP/s
  aggregate): `2.7e20 / 1.2e15 ≈ 225,000s ≈ 2.6 days`.
- **Cloud cost estimate**: 8x A100 x ~65 hours x ~$2/GPU-hr ≈
  **$1,000-2,000** for the *compute* alone (excludes storage, data
  pipeline, failed-run overhead, hyperparameter search — budget 2-3x
  for those in practice).

## GPT-3 scale (175B params) — for context only

- Public estimates put GPT-3's training compute around `3.14e23` FLOPs.
  At list-price cloud GPU rates this is commonly estimated at
  **$4-12 million** depending on hardware generation/utilization
  assumptions — far beyond what most teams should attempt; included
  here only so the relative scale of "toy model" -> "GPT-2-class" ->
  "GPT-3-class" is concrete.

## Fine-tuning (SFT) hardware

- Full fine-tuning of a 1-7B model: 1x 24-48GB GPU (A100/A6000/4090),
  hours not days, for a few thousand instruction examples.
- LoRA fine-tuning: dramatically lower memory (frozen base weights don't
  need optimizer state) — a 7B model can often be LoRA-fine-tuned on a
  single 16-24GB consumer GPU.

## RLHF/PPO hardware

RLHF is the most resource-intensive *stage* relative to model size
because at every PPO step you need, simultaneously, in memory: the
policy, a frozen reference copy, the frozen reward model, and a value
head — roughly 3-4x a single model's memory footprint, plus the cost of
*generating* full completions (an inherently sequential, low-throughput
operation) at every iteration. Budget accordingly: RLHF on a 7B-class
model typically wants multiple A100/H100-class GPUs even though SFT on
the same model might run on one.

## Inference hardware

- CPU inference (with dynamic int8 quantization, see
  `deployment/quantize.py`) is viable for small models (≤1B params) at
  low request volume / latency tolerance.
- GPU inference: a 7B model in fp16 needs ~14GB VRAM just for weights
  (rule of thumb: `2 bytes x N_params` for fp16, `1 byte x N` for int8,
  plus KV-cache memory which grows with `batch_size x context_length x
  n_layer x n_embd x 2` and can exceed weight memory for long-context,
  high-batch serving).
- TensorRT / ONNX Runtime compiled graphs typically give 1.5-3x inference
  throughput over plain PyTorch eager-mode serving on the same GPU, at
  the cost of a compilation step and reduced flexibility for dynamic
  control flow.
