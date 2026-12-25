# Learning a small memory while reading

## Slow weights and fast weights

Ordinary inference treats a pretrained model's weights as fixed. Its context-dependent memory lives in activations and caches. A fast-weight system also changes a small set of weights while reading the current context. Think of pretrained weights as a professional's general education and fast weights as temporary habits learned for one assignment. A separate notebook can still be needed for exact account numbers.

**LoRA** represents a weight change with two thin matrices. For a column input x, the original projection is `Wx`, with `W:[d_out,d_in]`. Use `A:[r,d_in]`, `B:[d_out,r]`, rank r much smaller than either width:

$$y=Wx+sBAx.$$

The base needs `d_out*d_in` parameters; the update needs `r*(d_in+d_out)`. With both widths 4096 and r=8, the update uses 65,536 parameters versus 16,777,216 for W: a 256-fold reduction in trainable parameter count. This is not a 256-fold reduction in total inference memory, since W remains. [LoRA](https://arxiv.org/abs/2106.09685) supplies the original method. This implementation uses `s=alpha/sqrt(r)` and forward hooks; its adapters are not permanently merged into base weights, so hooks add arithmetic and dispatch overhead during queries.

Rank measures the maximum dimension of the update's output subspace. Low rank limits capacity but does not directly correspond to a number of facts stored. INT8 packing limits precision further. A low-rank memory need not preserve a random identifier character for character even when its parameter count exceeds the identifier length.

## Test-Time Training (TTT)

TTT learns from the incoming sequence itself, without requiring human labels at query time. The input supplies its own targets: predict token t+1 from preceding tokens. In this repository, base parameters are frozen and only A/B tensors are optimized. Its loss is a gated next-token cross-entropy:

$$\mathcal L=\frac{\sum_t w_t[-\ln p_{\theta,\Delta W}(x_{t+1}\mid x_{c:t})]}{\max(1,\sum_t w_t)}.$$

`c` is the current chunk's beginning. The engine does not provide the entire original prefix as KV to each adaptation chunk. It trains local predictions, hoping the updates retain information useful for later queries. That is a practical compression heuristic, not supervised proof that the right question will be answered.

The [TTT layers paper](https://arxiv.org/abs/2407.04620) studies learned updateable hidden states. This repository applies online LoRA adaptation around an existing model; it is not simply an implementation of those pretrained TTT layers. Earlier work relates [linear attention to fast-weight programming](https://arxiv.org/abs/2102.11174). These are conceptual precedents, not head-to-head performance measurements.

## What actually happens in an adaptation pass

1. Discover supported projections and choose a budget-fitting rank.
2. Initialize A randomly with a fixed seed. Initialize B to zero, or a small direction from a pooled hidden summary where output width matches.
3. Freeze base parameters; make the A/B tensors trainable.
4. For each non-noise chunk, apply adapters with forward hooks and compute gated next-token loss.
5. Backpropagate, clip gradients, take AdamW steps, and bound each effective update's Frobenius norm.
6. Restore base `requires_grad` flags and remove temporary hooks; quantize adapters for storage.

The class named `AmortizedHypernetInit` is a deterministic initialization rule, not a trained neural hypernetwork checkpoint. It has no learned network mapping document embeddings into adapters. This naming distinction matters when comparing with amortized memory methods.

## Why a fixed learning rate can drift

With a longer document, more chunks mean more optimizer steps. Keeping a fixed learning rate can increasingly alter behavior, even when every step is small. Repeated boilerplate can also dominate useful facts. The code counts active chunks n and sets:

$$\eta_{eff}=\eta_0\min(1,4/\max(1,n)).$$

It reduces or skips learning for repeated eight-token shingles, skips chunks below 0.35 nats of loss, damps low-loss tokens, and directly modulates AdamW's step learning rate. Multiplying every gradient by a small constant alone does not necessarily proportionally shrink Adam's normalized update, because first and second moments scale together. Epsilon, clipping, decay, and optimizer history prevent this from being an exact invariance in every case.

The norm bound controls `||sBA||_F`, not answer error or output KL. A small parameter perturbation can change an argmax at a close decision boundary. Conversely, too tight a norm bound can preserve generic model behavior while learning too little about the document. It is an engineering tradeoff, rather than a theorem about perfect recall.

## Noise gates and forgetting

If sustained data looks incompressible, Stage 1 can set its learning gate to zero. This avoids fitting random filler. However, a random-looking identifier, minified code, or generated dependency file may be precisely what a later question asks about. Noise classification estimates relevance indirectly; it does not know future queries. Treating random data as irrelevant is a workload assumption.

`update_diff()` warm-starts adapters, decays an old B factor, and trains on supplied new tokens. This can be much cheaper than re-reading the source. It can also retain obsolete facts, accumulate interference, and lose information. The API merges memory and does not apply a real filesystem patch or delete semantic facts. The experiment on replacements records this explicitly.

## Small LoRA exercise

```python
import torch
torch.manual_seed(0)
W = torch.randn(6, 4)
A = torch.randn(2, 4, requires_grad=True)
B = torch.zeros(6, 2, requires_grad=True)
x = torch.randn(4)
y = W @ x + (B @ A) @ x
loss = (y - torch.ones(6)).square().mean()
loss.backward()
print(A.grad.norm(), B.grad.norm())
```

When B starts at zero, A's first gradient is zero while B's need not be. This initialization preserves the base output initially and still gives adaptation a direction to start learning. This exercise illustrates factorization; it does not reproduce the project's language-model loss.
