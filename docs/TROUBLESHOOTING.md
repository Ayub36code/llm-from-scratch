# Troubleshooting Guide

## Pretraining

**Loss is NaN/Inf almost immediately**
- Lower `max_lr` (try 1/3 to 1/10 of current value).
- Confirm gradient clipping is active (`--grad_clip 1.0`).
- If using fp16 mixed precision, confirm `GradScaler` is enabled (bf16
  doesn't need it and is more numerically robust if your GPU supports it
  — `torch.cuda.is_bf16_supported()`).
- Check for a corrupted/degenerate batch (e.g. all-pad sequence) feeding
  in -inf logits somewhere.

**Loss decreases then suddenly spikes ("loss spike")**
- Common in long training runs; usually self-recovers if grad clipping
  and a reasonable LR schedule are in place. If it doesn't recover,
  resume from the last good checkpoint with a slightly lower LR.
- Can be caused by a rare bad batch (extreely repetitive or out-of-
  distribution text) — consider data dedup/cleaning if spikes correlate
  with specific corpus regions.

**Loss plateaus / doesn't improve much past the first few hundred steps**
- Check `warmup_steps` isn't too long relative to `max_steps` (model
  spends most of its budget still warming up).
- Check the cosine schedule's `min_lr_ratio` floor isn't kicking in too
  early (i.e. `max_steps` set too low relative to how long you're
  actually training).
- Verify the tokenizer's vocab actually fits the data domain (e.g. a
  vocab trained on English Wikipedia will tokenize code or non-English
  text very inefficiently, capping achievable loss).

**Training is far slower than expected**
- Confirm you're actually using the GPU (`torch.cuda.is_available()`)
  and that data loading isn't the bottleneck (check `num_workers` on the
  DataLoader, or pin memory).
- Confirm `F.scaled_dot_product_attention`'s fused kernel path is being
  used (`model/attention.py`'s `self.use_flash` flag) rather than the
  manual fallback.
- For multi-GPU: verify gradients are actually being averaged across
  ranks each step (DDP) and that you're not accidentally running `N`
  independent single-GPU training runs (e.g. forgot `torchrun`).

## Tokenizer

**Lots of `<unk>` tokens during encoding**
- This BPE implementation is byte-level, so it should *never* need
  `<unk>` for any valid UTF-8 input — if you're seeing them, check that
  `encode()` is using a vocabulary that includes the full 256-byte base
  alphabet (i.e. you trained with `vocab_size > 256 + 4`).

**Tokenizer trained on one language performs poorly on another**
- Expected: BPE merge statistics are corpus-specific. Either include
  representative multilingual data in tokenizer training, or train/use
  a separate tokenizer per language/domain.

## Fine-tuning (SFT)

**Model degrades / forgets pretraining knowledge after SFT ("catastrophic forgetting")**
- Lower the SFT learning rate, reduce epochs, or switch to LoRA (which
  inherently limits how far the effective weights can move from the
  frozen base).
- Mix some pretraining-style data back into the SFT set if forgetting is
  severe.

**Model doesn't follow instructions / ignores formatting**
- Verify loss masking is correct (only assistant-turn tokens should have
  `label != -100`) — a common bug is accidentally supervising user/
  system spans too, which dilutes the instruction-following signal.
- Check the chat template at inference time exactly matches training
  (same tags, same whitespace) — small template mismatches between
  train and inference are a very common silent failure mode.

## RLHF / PPO

**Reward goes up but outputs become degenerate ("reward hacking")**
- Increase the KL coefficient `β` (more conservative, stays closer to
  the reference policy).
- Check the reward model's accuracy on held-out preference pairs isn't
  near-random — a poorly trained reward model gives the policy an easy,
  wrong signal to exploit.
- Add/strengthen the entropy bonus to discourage premature collapse to a
  narrow set of high-reward-but-low-diversity outputs.

**PPO loss explodes / policy collapses to repeating one token**
- Lower the policy learning rate; PPO is generally more sensitive to LR
  than supervised training.
- Reduce `ppo_epochs` per rollout batch (too many updates on stale
  rollout data drifts the ratio `r_t` far from 1, defeating the clip's
  stabilizing effect).
- Confirm advantage normalization (`(A - mean) / std`) is applied —
  unnormalized advantages with very different scales across batches are
  a common source of instability.

**Reward model assigns near-equal scores to chosen/rejected (low pairwise accuracy)**
- More/better preference data (quantity and label quality both matter).
- Verify the reward model is actually initialized from the SFT
  checkpoint (not from scratch) — this matters a lot for sample
  efficiency since it already "speaks the model's language".
- Check for label noise (ambiguous or inconsistent annotator judgments)
  in the preference dataset.

## Inference

**Generation is very repetitive**
- Increase `repetition_penalty`, use `top_k`/`top_p` instead of greedy/
  low-temperature, or check the model is sufficiently trained (small
  undertrained models are characteristically repetitive).

**Generation produces garbage with non-deterministic SDPA results**
- If you see numerically different outputs for the same prompt+seed
  across runs, check whether `F.scaled_dot_product_attention` is
  dispatching to a nondeterministic fused kernel — for strict
  reproducibility, set `torch.use_deterministic_algorithms(True)` (at a
  performance cost) or pin `torch.backends.cudnn.deterministic = True`.

**KV-cache decoding gives different results than full-sequence forward pass**
- Should be numerically near-identical (small floating point
  differences are expected/harmless); large differences indicate a bug
  in the cache-concatenation logic (check `model/attention.py`'s
  `key_value_cache` handling and the causal sub-mask construction for
  the cached-decode path).

## Deployment

**ONNX export numerically diverges from the PyTorch model**
- See `deployment/export_onnx.py`'s comments: PyTorch's legacy
  TorchScript-based ONNX exporter has a known quirk where some
  submodules reachable only through tied/shared weights are left in
  `.train()` mode after tracing. Always re-call `model.eval()`
  immediately after `torch.onnx.export()` if you do any further eager-
  mode inference with the same model object in the same process.

**Quantized model is barely faster (or slower) than fp32**
- Dynamic int8 quantization speedups depend on the CPU having efficient
  int8 kernels (AVX2/AVX-512-VNNI) and are most visible on larger
  models; tiny models and/or single-core sandboxes may show little to
  no speedup, or even overhead from quantize/dequantize operations
  dominating at small sizes.

**FastAPI server returns 503 "Model not loaded"**
- Confirm the `@app.on_event("startup")` handler ran (check the
  `MODEL_CKPT` / `TOKENIZER_DIR` environment variables point to valid
  paths) and that the checkpoint's `config` dict matches the
  `GPTConfig` fields expected by the currently installed model code
  (a config/code mismatch after refactoring is a common cause).
