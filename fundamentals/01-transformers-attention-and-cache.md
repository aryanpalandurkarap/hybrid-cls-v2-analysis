# From text to attention to a KV cache

## Start with the prediction problem

A language model predicts the next token from earlier tokens. A token is an integer naming a piece of text: a character, word fragment, punctuation mark, or special marker. Token count and character count are different. The CPU model here uses UTF-8 bytes as tokens; a production tokenizer commonly combines multiple characters into a token. This difference matters when selecting a source span or converting bits per token into bits per byte.

An embedding table converts each integer to a vector. For a batch of N sequences, each with T tokens and hidden width d, the hidden tensor has shape `[N,T,d]`. A decoder Transformer repeatedly mixes information across token positions with causal attention, transforms each position with a feed-forward network, and adds residual connections. Normalization controls activation scale. A final matrix maps hidden vectors to vocabulary logits. Softmax turns logits into probabilities:

$$p_i=\frac{\exp(z_i)}{\sum_j\exp(z_j)}.$$

During training, the target at position t is the actual next token. Cross-entropy `-ln p(target)` is large when the model predicts it poorly. Greedy decoding selects the largest logit. Sampling can choose other tokens, so identical first-token predictions do not guarantee identical long outputs. The attention-based architecture originates in [Attention Is All You Need](https://arxiv.org/abs/1706.03762); the following shape walkthrough is an educational derivation.

## Query, key, value: a library analogy

Imagine every previous token writes an index card. Its **key** describes when the card might help; its **value** holds the information to copy. The current token writes a **query** describing what it wants. Similar query/key pairs receive large weights. A weighted combination of the corresponding values becomes the answer.

All three are learned projections of hidden states, rather than literal questions, labels, or database records. With a single head and row-vector convention:

$$Q=XW_Q,\quad K=XW_K,\quad V=XW_V,$$
$$A=\operatorname{softmax}\left(\frac{QK^\top}{\sqrt{d_h}}+M\right),\quad Y=AV.$$

Here `X:[T,d]`, `Q,K:[T,d_h]`, `V:[T,d_v]`, and `A:[T,T]`. Causal mask M is zero for allowed positions and negative infinity for future positions. Dividing by `sqrt(d_h)` keeps dot-product scale manageable. Multiple heads learn different interactions; their outputs are concatenated and projected. Attention weights are context-dependent computations, not a guarantee that an explanation is correct.

```text
earlier hidden states ──W_K──► keys ─────┐
current hidden state ──W_Q──► query ───► similarity + mask ─► softmax weights
earlier hidden states ──W_V──► values ─────────────────────► weighted sum
```

For a numerical toy, let query `[1,0]`, keys `[[1,0],[0,1]]`, values `[[10,0],[0,20]]`. Scaled scores are approximately `[0.707,0]`, weights `[0.670,0.330]`, and the output `[6.70,6.60]`. Attention combines information; it need not select one card exactly.

## Why store keys and values?

At inference, earlier tokens' K and V tensors can be reused when the next token arrives. Recomputing the entire prefix on every decoding step wastes work. The **prefill** stage processes the input and builds its cache. The **decode** stage appends one token at a time and attends to old cache entries. The current query is normally short-lived, so there is no equally useful persistent Q cache.

With n attention layers, h KV heads, head width d_h, sequence length L, batch N, and b bytes per scalar:

$$M_{KV}=2NnLhd_hb.$$

The factor 2 is for K and V. For `N=1,n=32,h=8,d_h=128,b=2`, each token needs `131,072 B=128 KiB`; 32,768 tokens need `4 GiB`. These are illustrative architecture parameters, not measurements of this repository. Model parameters, temporary activations, allocator reserve, and generated tokens add memory beyond this formula.

Caching avoids old projections but **does not make ordinary attention constant-time in prefix length**. Each new query still compares with L keys and reads L values: O(L d_h) work per head. A dense full-prefix prefill has O(L² d_h) attention arithmetic. FlashAttention reduces intermediate storage and memory traffic through tiling while preserving exact attention; it does not turn the resident exact KV cache into constant memory. See [FlashAttention](https://arxiv.org/abs/2205.14135).

## GQA, recurrent states, and positions

Multi-head attention gives every query head its own KV head. Multi-query attention shares one KV head. Grouped-query attention (GQA) shares fewer KV heads across several query heads, reducing the coefficient in the cache formula. [GQA](https://arxiv.org/abs/2305.13245) describes this architecture change. It reduces bytes per token while leaving dependence on L linear.

Recurrent layers instead update a fixed-size state. Such a state may summarize an arbitrarily long stream, but exact arbitrary retrieval remains capacity-limited. The repository's mini-model mixes three recurrent-shaped blocks with one GQA block; it is a testing scaffold, not a downloaded pretrained Qwen checkpoint.

Rotary position embeddings (RoPE) rotate query/key coordinates according to token position. A cache built from selected excerpts at compacted positions is a new computation, not the original full-context cache with some rows deleted. Removing a passage changes the context of every retained token after it. In Hybrid CLS-v2, the retained excerpts are concatenated and re-prefilled, so both content and positions differ from the full-prefix baseline.

## Minimal executable attention exercise

Run in the investigation virtual environment:

```python
import math
import torch
q = torch.tensor([[1., 0.]])
k = torch.tensor([[1., 0.], [0., 1.]])
v = torch.tensor([[10., 0.], [0., 20.]])
weights = torch.softmax(q @ k.T / math.sqrt(k.shape[-1]), dim=-1)
print(weights, weights @ v)
```

Ask yourself: what happens when the query becomes `[0,1]`? What if the first value is removed from memory? The model can no longer reconstruct that value merely from an attention weight.
