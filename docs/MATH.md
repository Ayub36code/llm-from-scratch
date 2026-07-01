# Mathematical Derivations

## 1. Scaled dot-product attention

Given queries `Q ∈ R^(T×d_k)`, keys `K ∈ R^(T×d_k)`, values `V ∈ R^(T×d_v)`:

```
Attention(Q, K, V) = softmax( QK^T / sqrt(d_k) + M ) V
```

**Why divide by `sqrt(d_k)`?** Assume each entry of `Q` and `K` is i.i.d. with
mean 0, variance 1. Then for one entry of the dot product
`q·k = Σ_{i=1..d_k} q_i k_i`, the variance is:

```
Var(q·k) = Σ Var(q_i k_i) = Σ E[q_i²]E[k_i²] = d_k · 1 · 1 = d_k
```

So raw dot-product logits have standard deviation `sqrt(d_k)`, growing with
head dimension. Feeding large-magnitude logits into softmax makes it
saturate: the gradient of softmax w.r.t. its inputs is `p_i(1 - p_i)`-ish,
which vanishes as the distribution becomes near one-hot. Dividing by
`sqrt(d_k)` renormalizes the logits back to unit variance regardless of
`d_k`, keeping softmax in a well-conditioned regime throughout training.

**Causal mask `M`:** `M[i,j] = 0` if `j ≤ i`, else `-∞`. Adding `-∞` before
softmax forces `exp(-∞) = 0` for those entries, so position `i` provably
receives exactly zero attention weight from any position `j > i`.

## 2. Why attention works (representational view)

Self-attention computes, for each position `i`, a convex combination of
all `V` vectors:

```
output_i = Σ_j a_ij · v_j,    a_ij = softmax_j(scores_i)
```

This is a **content-based, all-pairs routing mechanism**: instead of a
fixed receptive field (convolution) or a fixed-decay recency window (RNN),
every position can directly read from every other position, with a
*learned, input-dependent* weighting. The `Q`/`K` projections let the model
decide, per input, "what kind of information am I looking for" (query)
and "what kind of information do I expose" (key) — the dot product
`q_i · k_j` is literally a learned similarity/compatibility function
between those two roles. This is why attention generalizes so well to
long-range dependencies that CNNs/RNNs struggle with: the path length
between any two positions is O(1) (a single attention hop), vs O(T) for
an RNN or O(log T) / O(T/kernel) for stacked convolutions.

## 3. Multi-head attention

Splitting `n_embd` into `n_head` groups of `head_dim = n_embd / n_head` and
running attention independently in each subspace, then concatenating, is
mathematically:

```
MultiHead(Q,K,V) = Concat(head_1, ..., head_h) W_O
head_i = Attention(Q W_i^Q, K W_i^K, V W_i^V)
```

Each head's `W_i^Q, W_i^K, W_i^V` are independent learned projections, so
each head can specialize in a different *type* of relationship (e.g. one
head might track subject-verb agreement, another local n-gram patterns,
another long-range coreference). This is empirically observed in trained
Transformers (see "BERT Rediscovers the Classical NLP Pipeline", Tenney
et al., 2019) even though nothing in the architecture explicitly enforces
this division of labor — it emerges from gradient descent finding it
useful.

## 4. Softmax cross-entropy loss and its gradient

For one position with true class `y` and logits `z ∈ R^V`:

```
p = softmax(z),  p_k = exp(z_k) / Σ_j exp(z_j)
L = -log p_y
```

The gradient w.r.t. logits has a famously clean form:

```
∂L/∂z_k = p_k - 1[k = y]
```

i.e. the gradient is simply "predicted probability minus the one-hot
target" — for the correct class it's `p_y - 1` (negative, pushing `z_y`
up), and for every other class it's `p_k` (positive, pushing `z_k` down).
This is why cross-entropy + softmax is such a numerically pleasant pairing
relative to, say, MSE on probabilities: the gradient magnitude scales
naturally with how wrong the prediction currently is.

## 5. LayerNorm

For a vector `x ∈ R^d` (one token's hidden state):

```
μ = (1/d) Σ x_i
σ² = (1/d) Σ (x_i - μ)²
LN(x) = γ ⊙ (x - μ) / sqrt(σ² + ε) + β
```

LayerNorm normalizes *across the feature dimension* for each token
independently (unlike BatchNorm, which normalizes across the batch
dimension for each feature) — this makes it batch-size-independent and
well-suited to variable-length sequence data, and is why every modern
Transformer uses it instead of BatchNorm. The learned `γ, β` let the
network undo the normalization if useful, so LayerNorm never strictly
reduces representational capacity, only reparametrizes optimization
dynamics (smoother loss landscape, less sensitive to weight-init scale).

**Pre-norm gradient argument:** in a pre-norm residual block,
`x_{l+1} = x_l + f(LN(x_l))`, the gradient w.r.t. an early layer's
parameters always has an "identity" path back to the loss:

```
∂L/∂x_l = ∂L/∂x_{l+1} · (I + ∂f(LN(x_l))/∂x_l)
```

The `I` term means gradients never have to flow *only* through the
(potentially small/large) Jacobian of `f`; there is always a direct,
norm-preserving path. Stack this `I + (...)` term over `n_layer` blocks
and the gradient norm stays well-behaved; in *post-norm* (`LN(x_l + f(x_l))`),
that direct identity path is itself renormalized at every layer, and the
products of many such renormalizations are what causes deep post-norm
Transformers to need careful warmup or they diverge.

## 6. Backpropagation through the embedding/LM-head weight tying

With `lm_head.weight = embedding.weight = E ∈ R^(V×d)`, the logits are
`z = h E^T` (`h` = final hidden state). Gradients from the LM-head loss
flow into `E` exactly as they would for an untied output projection, but
*also* the same `E` matrix is read at the input as `embedding(idx) = E[idx]`.
So `E` receives two additive gradient contributions every step: one
from "make token i's output-logit direction match contexts that should
predict it" and one from "make token i's input vector represent it well
for downstream layers". In practice (Press & Wolf, 2017) this coupling
acts as a beneficial regularizer and roughly halves the parameter count
attributable to the vocabulary, with no measurable quality loss for
GPT-2-scale models.

## 7. AdamW update rule

```
m_t = β1 m_{t-1} + (1-β1) g_t                     # 1st moment (mean)
v_t = β2 v_{t-1} + (1-β2) g_t²                     # 2nd moment (variance)
m̂_t = m_t / (1 - β1^t),  v̂_t = v_t / (1 - β2^t)    # bias correction
θ_t = θ_{t-1} - lr · ( m̂_t / (sqrt(v̂_t) + ε) + λ·θ_{t-1} )
```

The key difference from "Adam + L2 regularization" is the `+ λ·θ_{t-1}`
term being applied *outside* the `m̂/sqrt(v̂)` adaptive-rate division.
Under vanilla L2 (added directly to the gradient `g_t`), the effective
decay strength gets divided by `sqrt(v̂_t)` just like the gradient does
— so parameters with historically large gradients get *less* effective
weight decay, an unintended and parameter-dependent regularization
strength. Decoupling it (AdamW) makes weight decay behave like actual
weight decay (uniform shrinkage toward 0 at a controlled rate)
regardless of a parameter's gradient history.

## 8. KL divergence penalty in RLHF (PPO)

For two distributions over the next token, policy `π_θ` and reference
`π_ref`, the per-token KL divergence is:

```
KL(π_θ(·|s) || π_ref(·|s)) = Σ_a π_θ(a|s) log( π_θ(a|s) / π_ref(a|s) )
```

Computing the full sum over the vocabulary every step is expensive at
scale, so RLHF implementations typically use Schulman's unbiased
single-sample ("k1") estimator: for the action `a_t` actually sampled,

```
KL̂_t = log π_θ(a_t|s_t) - log π_ref(a_t|s_t)
```

`E_{a~π_θ}[KL̂_t] = KL(π_θ||π_ref)` exactly (by definition of expectation
over the sampling distribution), so this single term is an unbiased
(though higher-variance) estimate, cheap to compute since both log-probs
are already needed for the PPO ratio. This repo's `rlhf/ppo_trainer.py`
subtracts `β · KL̂_t` from the reward at every generated token (not just
at the end), which keeps the policy from drifting too far from the
reference distribution it started PPO from at every single step of
generation — the mechanism that prevents reward-hacking / pure noise
collapsing into a degenerate, fluent-but-meaningless policy.

## 9. PPO clipped objective

```
r_t(θ) = π_θ(a_t|s_t) / π_θ_old(a_t|s_t)        # probability ratio
L^CLIP(θ) = E_t[ min( r_t(θ) Â_t,  clip(r_t(θ), 1-ε, 1+ε) Â_t ) ]
```

If the advantage `Â_t > 0` (action was better than expected), increasing
`r_t` increases the unclipped term — but once `r_t > 1+ε` the clipped term
caps the objective's *gradient contribution* there (the min() picks the
flat clipped branch), so the optimizer has no incentive to push `r_t`
further past `1+ε` in a single update. Symmetric logic applies for
`Â_t < 0` and `r_t < 1-ε`. The net effect approximates a trust-region
constraint ("don't move the policy too far from the data it was
collected with") using only first-order gradient steps, which is why PPO
is dramatically simpler to implement than TRPO's actual constrained
optimization, while retaining most of its stability benefits in practice.

## 10. Generalized Advantage Estimation (GAE)

```
δ_t = r_t + γ V(s_{t+1}) - V(s_t)                  # TD residual
Â_t^GAE(γ,λ) = Σ_{l=0}^{∞} (γλ)^l δ_{t+l}
```

`λ=0` recovers the (low-variance, biased) 1-step TD advantage `δ_t`;
`λ=1` recovers the (unbiased, high-variance) full Monte-Carlo advantage.
GAE interpolates between them, exponentially down-weighting the
contribution of TD errors further in the future by `(γλ)^l` — in
practice `λ≈0.95` is a sweet spot that substantially reduces gradient
variance versus pure Monte-Carlo returns without introducing much bias,
which is what makes PPO trainable with relatively small rollout batches.
