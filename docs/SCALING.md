# Scaling Considerations

This document covers section 12 of the spec — topics that are explained
conceptually here rather than fully implemented in this educational
repo, because they only matter (and only become testable) at scales
beyond a single-GPU toy model: Flash Attention, Mixture of Experts, RAG,
and the three families of multi-GPU/multi-node parallelism.

## Why attention works

See `docs/MATH.md` §2 for the full derivation. In short: self-attention
gives every token an O(1)-hop, content-addressed path to every other
token's representation, with the routing weights themselves *learned and
input-dependent* (unlike convolution's fixed/local receptive field or an
RNN's fixed sequential decay). This is what lets Transformers model
long-range dependencies (e.g. resolving a pronoun to a noun 500 tokens
earlier) about as easily as short-range ones, which was the key practical
advantage that made them displace RNNs/LSTMs for language modeling.

## Computational complexity: O(n²)

For a sequence of length `T`, computing the full attention score matrix
`QK^T` costs `O(T² · d)` time and the matrix itself takes `O(T²)` memory
(per head, per layer, per batch element). This quadratic-in-sequence-
length cost is the single biggest practical constraint on context window
size: doubling context length quadruples attention compute/memory, while
the rest of the Transformer (embeddings, FFN, projections) only scales
linearly in `T`. This is precisely the bottleneck Flash Attention and
sparse/linear attention variants target.

For comparison, an RNN is `O(T · d²)` (linear in T, but sequential —
can't be parallelized across time), and a CNN with kernel size `k` and
`log_k(T)` dilated layers needed for full receptive field is
`O(T · k · d log_k T)`. Attention trades better parallelism and shorter
gradient paths for worse asymptotic scaling in `T`.

## Flash Attention

Flash Attention (Dao et al., 2022) does not change *what* is computed
(the mathematical output is identical scaled-dot-product attention) — it
changes *how* it's computed to avoid ever materializing the full `T×T`
score matrix in slow GPU HBM memory. It tiles `Q`, `K`, `V` into blocks
that fit in fast on-chip SRAM, computes attention block-by-block using
the online-softmax trick (maintaining running max/sum statistics so the
softmax normalization can be computed incrementally without seeing the
whole row at once), and writes out only the final `O(T·d)`-sized output.
This turns attention from memory-bandwidth-bound (dominated by reading/
writing the `O(T²)` score matrix) into compute-bound, giving 2-4x wall-
clock speedups and roughly linear (not quadratic) *memory* usage, with
*zero* change to the model's outputs or training dynamics. This repo's
`model/attention.py` uses PyTorch's built-in
`F.scaled_dot_product_attention`, which dispatches to a Flash-Attention-
style fused kernel automatically when running on supported GPUs.

## Mixture of Experts (MoE)

A standard FFN applies the *same* dense weights to every token. An MoE
FFN layer instead has `N` separate "expert" FFNs and a small learned
router that, per token, picks the top-`k` experts (commonly `k=1` or `2`)
to send that token through; the other `N-k` experts are not computed for
that token at all. This decouples **total parameter count** from
**per-token compute cost**: you can have, say, 8x the parameters of a
dense model in expert weights, while each token only pays the compute
cost of 1-2 experts (roughly the cost of a dense model 1/4 the total
size). This is why MoE models (Switch Transformer, Mixtral, GPT-4-class
systems believed to use MoE) can match or exceed the *quality* of a much
larger dense model at a fraction of the *inference* FLOPs — at the cost
of much higher VRAM (you must keep all experts loaded somewhere) and
nontrivial engineering for load balancing (an auxiliary "load balancing
loss" is added during training so the router doesn't collapse to using
only a few popular experts) and efficient all-to-all token routing
across devices.

## Retrieval-Augmented Generation (RAG)

Instead of relying solely on facts baked into model weights during
pretraining (which go stale and can't cite sources), RAG retrieves
relevant documents from an external corpus/vector database at inference
time and prepends them to the model's context before generation. The
pipeline is: (1) embed the user query with a (typically separate,
smaller) embedding model, (2) nearest-neighbor search a vector index
(FAISS, pgvector, etc.) for the top-k most similar document chunks,
(3) insert those chunks into the prompt, (4) generate conditioned on
both the query and the retrieved evidence. RAG directly addresses two of
the weaknesses listed in section 9/10 of this spec: it reduces
hallucination (the model can ground claims in retrieved text instead of
"recalling" possibly-wrong parameters) and gives a natural mechanism for
attribution/citation. It does **not** require retraining the base LLM,
which is why it's often the fastest way to add up-to-date or proprietary
knowledge to an existing model.

## Model parallelism

When a single model doesn't fit on one GPU's memory, **tensor
parallelism** splits individual weight matrices across devices (e.g. a
Linear layer's output dimension is split across 4 GPUs, each computing
1/4 of the output features, with an all-reduce to recombine) —
Megatron-LM popularized this specific split for attention and FFN
layers, chosen so it requires only one all-reduce per layer rather than
one per matrix multiply. **Pipeline parallelism** instead splits the
model *by layer*: GPU 0 holds layers 1-8, GPU 1 holds layers 9-16, etc.,
and micro-batches are streamed through the pipeline so multiple GPUs are
busy on different micro-batches simultaneously (otherwise a naive layer
split would leave every GPU but one idle at any given moment — the
"bubble" problem, mitigated with schedules like GPipe/PipeDream that
interleave forward and backward passes across micro-batches).

## Data parallelism

When the model *does* fit on one GPU but you want to train faster /
on more data, **data parallelism** replicates the *entire* model on
every GPU, splits each training batch across GPUs, and after each
backward pass all-reduces (averages) gradients across replicas before
the optimizer step — this is what `nn.parallel.DistributedDataParallel`
(used in `training/train.py`) implements. **ZeRO** (Zero Redundancy
Optimizer; DeepSpeed) extends this by *also* sharding the optimizer
state, gradients, and (ZeRO-3) parameters themselves across data-parallel
ranks instead of fully replicating them — trading some extra
communication for dramatically lower per-GPU memory, which is usually
the actual bottleneck (not compute) when scaling up model size on a
fixed GPU memory budget.

## Putting it together: 3D parallelism

Real large-model training (GPT-3/4 class) combines all three: tensor
parallelism within a node (fast NVLink interconnect, needed because
tensor-parallel communication happens every layer), pipeline parallelism
across groups of nodes, and data parallelism across the outermost
replica groups (least communication-sensitive, since gradient all-reduce
only happens once per step). Choosing the split sizes for each axis given
a fixed GPU count and target model size is itself an optimization
problem solved by tools like Megatron-LM's auto-parallelization search or
manually via the cost/communication tradeoffs each axis implies.
