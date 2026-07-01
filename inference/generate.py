"""
inference/generate.py
======================
All standard decoding strategies for autoregressive generation, plus
KV-cached streaming generation and context-window management.

Decoding strategies implemented
--------------------------------
- Greedy: argmax token at every step. Deterministic, often repetitive/dull.
- Temperature sampling: divide logits by T before softmax.
    T < 1 sharpens the distribution (more deterministic, less diverse).
    T > 1 flattens it (more random, more diverse, more mistakes).
    T -> 0 recovers greedy decoding.
- Top-k sampling (Fan et al., 2018): zero out all but the k highest-
  probability tokens, renormalize, then sample. Bounds the "long tail" of
  low-probability garbage tokens that pure temperature sampling can still
  pick.
- Top-p / nucleus sampling (Holtzman et al., 2019): keep the smallest set
  of tokens whose cumulative probability >= p, renormalize, then sample.
  Adapts the candidate pool size to the model's confidence at each step
  (a peaked distribution keeps very few tokens; a flat one keeps many),
  which top-k (fixed pool size) cannot do.
- Beam search: maintain the top-`beam_width` highest cumulative-log-prob
  partial sequences at every step, expanding all of them and keeping only
  the best `beam_width` survivors. Deterministic and exact (within beam
  width) MAP-style decoding, classically used for tasks with a single
  "correct" output (translation, summarization) where diversity matters
  less than picking the single most probable sequence.

Context window management: if the running sequence would exceed
`block_size`, we truncate from the left (drop oldest tokens) so the model
always sees a valid window -- mirrors how production chat APIs truncate
conversation history that exceeds the context limit.
"""

import sys
import os
from dataclasses import dataclass
from typing import Iterator, List, Optional

import torch
import torch.nn.functional as F

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from model.gpt_model import GPTModel


@dataclass
class GenerationConfig:
    max_new_tokens: int = 100
    temperature: float = 1.0
    top_k: Optional[int] = None
    top_p: Optional[float] = None
    do_sample: bool = True          # False -> greedy
    eos_token_id: Optional[int] = None
    beam_width: int = 1              # > 1 activates beam search (overrides sampling)
    repetition_penalty: float = 1.0  # >1 discourages repeating already-generated tokens


def _apply_repetition_penalty(logits: torch.Tensor, generated: torch.Tensor, penalty: float):
    if penalty == 1.0:
        return logits
    for b in range(generated.size(0)):
        seen = torch.unique(generated[b])
        logits[b, seen] /= penalty
    return logits


def _filter_top_k_top_p(logits: torch.Tensor, top_k: Optional[int], top_p: Optional[float]) -> torch.Tensor:
    """Apply top-k then top-p filtering to a (B, vocab) logits tensor,
    setting filtered-out entries to -inf so softmax assigns them ~0 prob."""
    if top_k is not None and top_k > 0:
        top_k = min(top_k, logits.size(-1))
        kth_val = torch.topk(logits, top_k, dim=-1).values[:, -1].unsqueeze(-1)
        logits = torch.where(logits < kth_val, torch.full_like(logits, float("-inf")), logits)

    if top_p is not None and 0.0 < top_p < 1.0:
        sorted_logits, sorted_idx = torch.sort(logits, descending=True, dim=-1)
        probs = F.softmax(sorted_logits, dim=-1)
        cum_probs = torch.cumsum(probs, dim=-1)
        # keep the smallest prefix whose cumulative prob >= top_p
        sorted_mask = cum_probs - probs > top_p   # tokens to drop (strictly after nucleus)
        sorted_logits = sorted_logits.masked_fill(sorted_mask, float("-inf"))
        logits = torch.full_like(logits, float("-inf")).scatter(-1, sorted_idx, sorted_logits)

    return logits


@torch.no_grad()
def generate(model: GPTModel, idx: torch.Tensor, gen_cfg: GenerationConfig) -> torch.Tensor:
    """Non-streaming sampling/greedy generation using KV-cache for O(T)
    (instead of O(T^2)) incremental decoding cost."""
    if gen_cfg.beam_width > 1:
        return beam_search(model, idx, gen_cfg)

    model.eval()
    device = idx.device
    block_size = model.config.block_size

    # Prime the cache with the prompt
    idx = idx[:, -block_size:]
    logits, _, caches = model(idx, use_cache=True)
    generated = idx

    for _ in range(gen_cfg.max_new_tokens):
        last_logits = logits[:, -1, :] / max(gen_cfg.temperature, 1e-5)
        last_logits = _apply_repetition_penalty(last_logits, generated, gen_cfg.repetition_penalty)

        if gen_cfg.do_sample:
            filtered = _filter_top_k_top_p(last_logits, gen_cfg.top_k, gen_cfg.top_p)
            probs = F.softmax(filtered, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)
        else:
            next_token = torch.argmax(last_logits, dim=-1, keepdim=True)

        generated = torch.cat([generated, next_token], dim=1)

        if gen_cfg.eos_token_id is not None and (next_token == gen_cfg.eos_token_id).all():
            break

        # Context window management: if caches would exceed block_size,
        # a production system would evict the oldest cached positions
        # (sliding window). Here we simply stop growing past block_size.
        if generated.size(1) >= block_size:
            break

        logits, _, caches = model(next_token, kv_caches=caches, use_cache=True)

    return generated


def generate_stream(model: GPTModel, idx: torch.Tensor, gen_cfg: GenerationConfig) -> Iterator[int]:
    """Generator version of `generate`: yields one new token id at a time,
    as soon as it's produced -- this is what powers token-by-token
    streaming in a chat UI / SSE endpoint (see deployment/serve.py)."""
    model.eval()
    block_size = model.config.block_size
    idx = idx[:, -block_size:]

    with torch.no_grad():
        logits, _, caches = model(idx, use_cache=True)
        generated = idx

        for _ in range(gen_cfg.max_new_tokens):
            last_logits = logits[:, -1, :] / max(gen_cfg.temperature, 1e-5)
            last_logits = _apply_repetition_penalty(last_logits, generated, gen_cfg.repetition_penalty)

            if gen_cfg.do_sample:
                filtered = _filter_top_k_top_p(last_logits, gen_cfg.top_k, gen_cfg.top_p)
                probs = F.softmax(filtered, dim=-1)
                next_token = torch.multinomial(probs, num_samples=1)
            else:
                next_token = torch.argmax(last_logits, dim=-1, keepdim=True)

            token_id = next_token.item()
            yield token_id

            if gen_cfg.eos_token_id is not None and token_id == gen_cfg.eos_token_id:
                return
            generated = torch.cat([generated, next_token], dim=1)
            if generated.size(1) >= block_size:
                return
            logits, _, caches = model(next_token, kv_caches=caches, use_cache=True)


@torch.no_grad()
def beam_search(model: GPTModel, idx: torch.Tensor, gen_cfg: GenerationConfig) -> torch.Tensor:
    """
    Classic beam search for B=1 input prompts (extending to batched
    prompts follows the same pattern per-example).

    State: `beam_width` candidate sequences, each with a cumulative
    log-probability. At every step we expand every beam by every
    possible next token, then keep only the global top `beam_width`
    (sequence, score) pairs.
    """
    assert idx.size(0) == 1, "This reference beam_search implementation expects a single prompt (B=1)"
    model.eval()
    device = idx.device
    k = gen_cfg.beam_width
    vocab_size = model.config.vocab_size

    beams = idx.repeat(k, 1)                       # (k, T)
    beam_scores = torch.zeros(k, device=device)     # cumulative log-prob
    finished = torch.zeros(k, dtype=torch.bool, device=device)

    for step in range(gen_cfg.max_new_tokens):
        logits, _, _ = model(beams[:, -model.config.block_size:])
        log_probs = F.log_softmax(logits[:, -1, :], dim=-1)   # (k, vocab)

        # don't let already-finished beams keep accumulating score from new tokens
        candidate_scores = beam_scores.unsqueeze(1) + log_probs               # (k, vocab)
        candidate_scores[finished] = beam_scores[finished].unsqueeze(1).expand(-1, vocab_size)

        if step == 0:
            # all k beams are identical copies of the prompt -> only consider beam 0's expansions
            flat_scores = candidate_scores[0]
            topk_scores, topk_idx = torch.topk(flat_scores, k)
            beam_idx = torch.zeros(k, dtype=torch.long, device=device)
            token_idx = topk_idx
        else:
            flat_scores = candidate_scores.view(-1)
            topk_scores, flat_idx = torch.topk(flat_scores, k)
            beam_idx = flat_idx // vocab_size
            token_idx = flat_idx % vocab_size

        beams = torch.cat([beams[beam_idx], token_idx.unsqueeze(1)], dim=1)
        beam_scores = topk_scores
        finished = finished[beam_idx] | (token_idx == (gen_cfg.eos_token_id or -1))

        if finished.all() or beams.size(1) >= model.config.block_size:
            break

    best = torch.argmax(beam_scores)
    return beams[best:best + 1]
