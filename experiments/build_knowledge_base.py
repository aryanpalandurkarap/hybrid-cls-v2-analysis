"""Build the authored knowledge base plus mechanically indexed reference appendices."""
import ast
import json
import re
import textwrap
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
UP = ROOT.parent / 'hybrid-cls-v2-upstream'
COMMIT = (ROOT/'sources/upstream-commit.txt').read_text().strip()
BASE = f'https://github.com/Symbolia-Assurance/hybrid-cls-v2/blob/{COMMIT}/'
SYMS = json.loads((ROOT/'sources/symbol-index.json').read_text())


def ref(file, symbol=None, line=None):
    if symbol:
        entry = next(s for s in SYMS if s['file']==file and s['name']==symbol)
        line = entry['start']
    label = f'{file}:{line}' if line else file
    return f'[{label}]({BASE}{file}' + (f'#L{line}' if line else '') + ')'


def write(path, content):
    p = ROOT/path
    p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(textwrap.dedent(content).strip()+'\n',encoding='utf-8')


write('fundamentals/01-transformers-attention-and-cache.md', r'''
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
''')

write('fundamentals/02-lora-fast-weights-and-test-time-training.md', r'''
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
''')

write('fundamentals/03-quantization-cls-bloom-and-compression.md', r'''
# Two kinds of memory, small numbers, and an overflow alarm

## Quantization as a ruler with fewer marks

A float32 scalar uses four bytes. A signed 8-bit integer uses one byte; a 4-bit integer uses half a byte when packed. Quantization maps floating values onto a finite grid. If a row has maximum absolute value m and integer limit q_max, use scale `s=m/q_max`:

$$q=\operatorname{round}(x/s),\quad \hat x=sq.$$

For values within the chosen range and ideal arithmetic, rounding error is at most s/2 per scalar. A large outlier makes s large for the whole group, damaging small values. More scales reduce that error but consume memory and add computation.

The repository quantizes each final dimension row of KV with a float32 scale. INT4 uses integer values -7 through +7, adds 7, then stores two nibbles per byte. It uses fifteen grid levels, not a general floating-point FP4 format. INT8 uses -127 through +127. The neocortex uses one scale for each whole A and whole B tensor. The configuration string `fp8` does not select native FP8 packing in the inspected `_pack_adapters` code; the independent check records the actual tensor dtype.

A 128-element KV row costs 256 bytes in BF16. Its INT4 payload costs 64 bytes plus a 4-byte scale: 68 bytes, approximately 3.76 times smaller. There can also be odd-length padding, shape metadata, and Python container overhead. Dequantization produces floating tensors again; a small packed cache is not the same as a small peak query working set. Structured Hugging Face cache objects follow a raw-clone fallback in this code, so `bits=4` alone does not establish that those objects were quantized.

## Complementary Learning Systems

[McClelland, McNaughton, and O'Reilly (1995)](https://pubmed.ncbi.nlm.nih.gov/7624455/) describe complementary memory systems that support rapid learning and integration with existing structured knowledge. The repository borrows the names *neocortex* for fast-weight semantic memory and *hippocampus* for selected verbatim token spans. This is a useful design analogy; it is not a validated biological simulation. In the implementation, even the neocortex adapts during prefill, and there is no biological offline consolidation process.

Imagine preparing for a meeting. You learn the general argument, keep a small sheet of exact names and numbers, and mark the topics for which you must consult the full file. Those correspond to adapters, episodic tokens, and the spill boundary. A person forgetting an unmarked detail is also the central limitation of this design: an alarm cannot report an omission it never recognized.

## Bloom filters: a compact 'maybe' set

A Bloom filter is a bit array plus k index functions. Insert a symbol by setting its k positions. Query it by checking those positions. If any bit is zero, the symbol was not inserted; if all are one, it may have been inserted. Other symbols may have set those same bits, so false positives occur. Standard insertion-only filters have no false negatives for correctly inserted items when the same indexing and normalization are used. That guarantee says nothing about facts never inserted.

The [original Bloom paper](https://pages.cs.wisc.edu/~markhill/restricted/cacm70_bloom.pdf) introduces this space/error tradeoff. The project's Python filter has 128 bytes by default, 1024 bits, and four positions per whole symbol. It records selected *evicted* symbol names rather than every token. It is an overflow index, not a store of the evicted text.

With m bits and n inserted distinct symbols under ideal independent uniform hashing, a bit stays zero with probability approximately `exp(-kn/m)`. Thus:

$$P_{FP}\approx(1-e^{-kn/m})^k.$$

For `m=1024,k=4,n=40`, this is about 0.044%. At 50% bit fill, the approximation is `0.5^4=6.25%`. The saturation fuse triggers above 50% fill; it does not promise FPR below 1% at every load below that threshold. Actual finite-sample rates depend on the inputs and index construction. An empty filter has zero false positives trivially, which is why a clean-repository `0/200` result does not establish a populated filter's operating curve.

## Context compression is more than quantization

Quantization represents approximately the same cache entries with fewer bits. Eviction keeps fewer entries. Retrieval finds relevant source passages when a question arrives. Fast weights learn a task-specific state from a document. Summarization replaces text with generated text. Hybrid CLS-v2 combines fast weights with span selection, then quantizes the span-derived cache where its representation supports that path.

Lossless compression guarantees reconstructing the exact input. Predictive compression aims to preserve useful outputs for a query distribution. A 1 KiB summary can help answer questions about a very long repetitive file while failing to reproduce a random 128-bit ID. Neither a flat byte count nor a low average next-token KL proves success on every future question.

The overflow flag is a policy estimate using observed evictions, a dropped-score accumulator, and noise fraction. The values called `excess_bits` include heuristic floors and score transformations. They are not a count of independently measured lost Shannon information. The flag is useful operational telemetry; treating it as a universal completeness certificate would be an error.

## Quick understanding checks

- If a random key is absent from both adapters and episodic tokens, can a Bloom filter recover it? No: it can only request an external lookup if the key's eviction was tracked.
- If a cache uses 4-bit storage, does the attention multiplication necessarily run in 4-bit arithmetic? No: this implementation dequantizes before attention.
- If the model's general knowledge guesses an answer correctly without context, does that prove memory preserved the relevant clause? No: include changed-answer controls and a no-context baseline.
- If a register stays 27 MiB as source length doubles, has information theory been violated? No: the mapping is lossy, and exact fallback may still need the original source.
''')

write('architecture/README.md', f'''
# Architecture: what is stored, learned, and returned

The implementation is a bounded **document-conditioned serving state**, not a lossless replacement for every original KV entry. It performs local context analysis and adaptation, keeps selected raw tokens, and rebuilds their KV under the adapted model. Query results are logits plus a policy flag; the core engine does not generate a full answer or retrieve original source on its own.

## Three memory lifetimes

| Lifetime | Contents | Bound with respect to original length L |
|---|---|---|
| Prefill input and working state | Complete token tensor, optional text/offsets, O(L) routing arrays, candidate lists, chunk logits, gradients and optimizer tensors | O(L) input/profile memory plus model and chunk/adapter workspaces |
| Cold register | Packed INT8 A/B factors and scales, bounded episodic token buffer, valid length, Bloom/stats, configuration and metadata | Fixed tensor payload for fixed model/config; serialization and object overhead add bytes |
| Warm session | Cold register plus floating adapters plus materialized episodic KV/recurrent state | Bounded independently of L, but exceeds the cold-register budget and depends on model dimensions/token cap |

The model itself exists throughout. Query working state adds unpacked or cloned cache tensors, activations, logits, and possibly a growing generated-token cache. Host-side original source may be needed for escalation. `measure_physical_tensor_bytes` counts reachable tensor storages, not process RSS or every Python byte. {ref('hybrid_cls_v2/engine.py','measure_physical_tensor_bytes')}

The authors' own generative Suite D receipt reports **93,878,000 session-cache bytes**, in addition to the 28,515,492-byte cold register. For its 130 targets, the neocortex payload implies 28,508,160 adapter elements after subtracting two float32 scales per target; the source's BF16 CUDA unpack adds about 57,016,320 bytes. Combining cold state, those adapters, and reported cache gives approximately 179,409,812 bytes (171.10 MiB) before query copies/model/workspace. This is a source-derived accounting illustration from an author-reported receipt, not a new GPU measurement, and cold CPU tensors versus GPU tensors must be budgeted on their respective devices.

## Input → register

`CLSV2Engine.prefill(model, token_ids, source_text, site_table, repo_id, offset_mapping)` validates a single-sequence shape and optionally enforces FP32 MoE router weights. It calls three cooperating components:

1. **AmbientSurprisalRouter.route:** read chunks with overlap, compute next-token probabilities, collect temporary surprisal/entropy, estimate empirical compressibility, gate sustained noise, build intrinsic/plugin candidate spans and a pooled hidden summary.
2. **NeocortexFastWeights.prefill:** choose rank and projections that fit the adapter allocation, initialize or warm-start low-rank factors, run chunked gated TTT with habituation and norm bounds, then pack to INT8.
3. **HippocampusEpisodicStore.select_and_pack:** allocate a fixed token buffer; keep all non-noise tokens if they fit, otherwise reserve a tail and greedily retain candidate spans. Track some evicted symbols in the spill filter.

The engine packages the two stores with repo identity metadata, scalar telemetry, and an authentication tag, then enforces tensor-payload budget checks. {ref('hybrid_cls_v2/engine.py','CLSV2Engine.prefill')}

## Register → active session

`materialize_session()` unpacks A/B factors into floating tensors once. With those adapters temporarily installed, it runs a forward pass on the bounded episodic token sequence. Tuple K/V caches are quantized; arbitrary structured cache objects are copied in their native form. The session records token count, materialization time, and prefill-call count. {ref('hybrid_cls_v2/engine.py','CLSV2Engine.materialize_session')} {ref('hybrid_cls_v2/hippocampus.py','quantize_kv_cache')}

The word *once* refers to computing the episodic tokens' model states. Each subsequent query still dequantizes tuple caches or deep-clones structured caches. This avoids token replay but does not eliminate per-query preparation or allocation.

## Session → logits

`query()` evaluates spill status from the register and optional caller-supplied symbols. It materializes a fresh query-specific past state, sets position offset to the compact episodic length, applies the session adapters with hooks, and forwards only query tokens. The returned `CLSV2QueryResult` contains logits, spill decision, timing, cache-use indicator, token count, hit index, and repo ID. {ref('hybrid_cls_v2/engine.py','CLSV2Engine.query')}

Even if spill is set, core `query()` still computes compressed logits. The caller must honor `should_escalate_to_ol`. The separate serving router can recompute on complete context after a flagged result. That path needs original `context_ids` supplied with the request. It is not a built-in persistent source retrieval service.

## Incremental update

`update_diff()` analyzes only the supplied diff tokens, warm-starts packed factors with decay, and merges newly packed spans into old episodic tokens. It recomputes register metadata/tags and checks byte limits. Cost is independent of the historical original length when budget/model are fixed, but includes O(B) unpack/repack/merge work. The input is text to learn, not a unified diff parser. Deletion, rename, version provenance, and contradiction resolution are application responsibilities. {ref('hybrid_cls_v2/engine.py','CLSV2Engine.update_diff')} {ref('hybrid_cls_v2/hippocampus.py','HippocampusEpisodicStore.merge_diff_pack')}

## Serving policy

`HybridServingRouter` uses fixed length/reuse thresholds (8192 tokens or two expected queries by default) and an LRU of at most 64 sessions. These are heuristics, not measured online cost estimates. Cache identity is the caller-provided string, with no context/model/tokenizer revision validation on a cache hit. A miss pre-fills and materializes. A spill result invokes `_run_standard_kv`, which concatenates context and query and runs a full forward with `use_cache=False`; this is not a native paged-serving KV scheduler. {ref('hybrid_cls_v2/serving_router.py','HybridServingRouter.get_or_create_session')} {ref('hybrid_cls_v2/serving_router.py','HybridServingRouter._run_standard_kv')}

The module docstring promises fallback on unexpected errors, but `query_context` has no general exception handler. The router is an illustrative policy wrapper, not a production inference gateway. Its cache is count-limited, not byte-limited, and has no locking.

## Internal communication contracts

| Producer → consumer | Structure | Meaning |
|---|---|---|
| Tokenizer/application → engine | `[1,L]` integer tensor, optional text and offset pairs | Aligned source stream; single sequence only |
| Structural extractor → router | `SiteRecord` | Character ranges, canonical symbol, kind, priority, critical flag |
| Semantic extractor → router/store | `CandidateSpan` | Token half-open range, score, excess score, symbol, kind, critical flag |
| Router → neocortex/store | `RoutingProfile` | O(L) gates, noise flags, scores, candidates, hidden summary, estimated FLOPs |
| Planner → optimizer/packer | `NeocortexBudgetPlan` | Module names and widths, common rank, dtype label, allocation |
| Packer → register | `PackedNeocortex`, `PackedHippocampus` | Detached CPU tensor payloads and small metadata |
| Materializer → query | `CLSV2Session` | Floating adapters and immutable cache snapshot |
| Spill boundary → caller | `SpillDecision` | Within/noise/capacity status, conservative escalation signal |

See [diagrams](../diagrams/README.md) and [source walkthrough](../source-code-analysis/README.md) for exact boundaries and pinned entry points.
''')

write('architecture/component-removal-and-failure-effects.md', '''
# Why each component exists, and what removing it changes

These are mechanism-based predictions from code inspection, not newly measured ablation scores. Actual benchmark ablations would need a trained model and controlled runs.

| Component | Purpose | If removed or disabled | Important interaction |
|---|---|---|---|
| Chunking | Bounds model-forward sequence length and adaptation workspace | Full dense prefill can require quadratic attention work/temporary storage | Local chunk contexts differ from a full-prefix forward |
| Overlap | Supplies preceding context across routing chunk boundaries | Boundary tokens get poorer estimates or missing context | TTT uses separate non-overlapping chunks |
| Empirical compressibility estimate | Helps noise routing when model is uncalibrated | Random synthetic model logits alone may classify clean data badly | Combines with model bpb by minimum; not a semantic relevance test |
| Noise gate | Avoids fitting sustained high-entropy filler | More training on random/structural noise, possible drift | Also removes candidate spans and tail tokens in shed regions |
| Intrinsic salience | Finds surprising or concentrated-choice regions without language-specific plugins | Novel-schema details rely on plugins, window peaks, or recency | Requires useful calibrated distributions; probability shape is not semantic truth |
| Structural plugins | Explicitly identify guards, constants, IDs, constraints | Pure intrinsic route can miss low-ranked exact details | Canonical plugin symbol names also support spill lookup |
| LoRA fast weights | Encodes distributed document-specific adaptation | Answers depend on base model plus selected excerpts | Setting ttt_steps=0 still permits a small initializer unless hypernet initialization is also disabled |
| Budget planner | Fits rank and targets to packed allocation | Adapters may exceed B or fail to target supported layers | Rank cap and target subset prevent actual use of the entire nominal allocation |
| FP32 router guard | Stabilizes supported MoE gate computation | Mixed-precision routing may select different experts | Mutates weights/dtype and wraps forward persistently; test compatibility with serving stack |
| Habituation | Reduces redundant updates from repetitive chunks | More optimizer work and repeated boilerplate influence | Bounded shingle set eventually stops recording new shingles |
| Trust-region clamp | Limits per-module effective parameter change | Sequential updates can drift further | Small Frobenius change does not prove small output KL |
| Episodic token buffer | Preserves exact selected source fragments | Exact names/numbers must survive through weights alone | Re-prefilled fragments lose original positions and omitted links |
| Recency tail | Keeps recent local continuation context | Last lines may be omitted if not scored highly | Tail competes with earlier critical spans |
| Quantization | Reduces stored tensor payload | More bytes per session/register | Dequantization/query copy work and quantization error disappear when disabled/replaced |
| Spill filter and stats | Signals tracked loss and overload | No built-in warning of those evictions | Cannot report unrecognized/truncated/untracked facts reliably |
| Materialization | Avoids replaying episodic tokens for every query | Need per-query replay or no episodic attention | Session holds additional floating adapters/cache memory |
| Exact fallback | Answers flagged requests with complete provided context | Caller may expose compressed results despite capacity warning | Original source and full resource cost remain necessary |
| LRU serving router | Bounded session reuse and coarse route choice | Application must manage sessions and route itself | Must namespace keys and invalidate on source/model changes |

Removing a bottleneck can shift cost elsewhere: storing raw tokens saves cold bytes but re-materializing them costs a model forward; precomputing KV saves that forward but uses more warm memory. This project makes that trade once per session.
''')

write('mathematical-analysis/README.md', r'''
# Derivations and the limits of the bounds

## Variables and units

Use L for original tokens, Q for query tokens, G for generated tokens, C for chunk length, O for overlap, n for full-attention layers, h for KV heads, d_h for head width, V for vocabulary, r for adapter rank, P for total adapter elements, K for retained episodic tokens, and B for cold tensor budget in bytes. Use A/B_m for LoRA matrices when B already names the byte budget. One KiB is 1024 bytes, one MiB is 2²⁰ bytes; one MB is 10⁶ bytes. Report dimensionless ratios by dividing **bytes by bytes**.

## Exact tensor payload accounting

For target modules m, each low-rank pair has `r(d_in,m+d_out,m)` scalar parameters. Each is packed into one int8 byte, with two float32 scales per module:

$$P=\sum_m r(d_{in,m}+d_{out,m}),\quad M_{neo}=P+8|\mathcal T|.$$

The planner reserves 128 bytes from the neocortex allocation and picks the largest feasible rank up to 32. If full target coverage at rank 1 does not fit, it greedily keeps a deeper subset. It does not pad unused allocation to 90% of the budget. Thus **90% allocation is not a minimum actual occupancy**.

With spill filter m_b bytes and token width w=1 for vocabulary ≤256, otherwise w=4:

$$B_{hip}=\lfloor fB\rfloor,\quad K_{cap}=\min\left(K_{max},\left\lfloor\frac{B_{hip}-(m_b+16+4)}{w}\right\rfloor\right),$$
$$M_{hip}=wK_{cap}+4+m_b+16,\quad M_{cold}=M_{neo}+M_{hip}\le B.$$

The 16 bytes are four float32 spill stats; 4 bytes store valid token count. These are payload-storage formulas. Module-name strings, tensor objects, Python mappings, metadata, configuration, identity bytes, and binary serialization headers add overhead. A theoretical fixed-budget object also needs bounded external identifiers; `repo_id` is a supplied Python string rather than part of the tensor-byte check. With fixed model/config these are independent of L in ordinary use, but `exact_bytes()` does not mean total process or serialized bytes.

## Warm-session budget

If unpacked adapters use s_a bytes per scalar, they add approximately `s_a P` beyond the cold register. For standard K/V tensors with H total KV rows, row width D, and n_e scalars:

$$M_{qKV}\simeq\lceil n_e b_q/8\rceil+4H.$$

Dequantization adds a floating cache of about `s_k n_e` bytes while the packed cache remains resident. A structured raw-cache fallback may instead hold native floating/recurrent tensors and clone them per query. Therefore:

$$M_{warm}\approx M_{cold}+s_aP+M_{episodic-cache}+M_{objects},$$
$$M_{peak-query}\gtrsim M_{warm}+M_{query-cache-copy}+M_{activations}+M_{logits}.$$

All are independent of original L at fixed K/model, but no proof bounds the sum by B. The model's weights add `M_model` globally. For concurrent sessions S, do not multiply only the cold register unless the sessions truly remain cold and swap on demand.

## Why prefill can be linear in L

The routing pass runs fixed-size chunks. Number of forwards is approximately `L/(C-O)`; per-chunk dense attention costs O(C²d) and linear projections cost O(Cd²) per layer. Thus total is O(L C²d/(C-O)+L C d²/(C-O)), linear in L for fixed C/O/model. Chunked TTT similarly costs O(L/C) fixed-length forward/backward operations, plus adapter optimization. This is achieved by **not retaining full-prefix attention across routing/TTT chunks**, so it is not exact conventional prefill computed faster.

Routing profiles allocate multiple length-L arrays. Chunking bounds model activations, not total host/device profile memory. Candidate sort costs O(S log S); default extractors bound retained records to 4096 after collecting/sorting, intrinsic peak counts are bounded, and caller-injected site tables can be larger. Quantiles, sorting and Python extraction make a blanket strict O(L) statement require assumptions. The reported FLOPs are analytical estimates from `estimate_chunk_forward_flops`, not hardware profiler counts; the mini MoE loops can evaluate each expert on the whole chunk and mask afterward, further separating estimated active FLOPs from executed kernels.

## Query and generation cost

For fixed K, reading Q query tokens costs roughly O(QK d + Q²d + Qd²) across the relevant attention/projection layers, plus adapter products O(QP) and cache preparation. It is constant in original L, not constant in Q, G, model size, or session count. Autoregressive generation with a resident growing exact query cache depends on K+Q+G. A complete response can also trigger O(L)-state or full-prefix fallback.

## Noise and salience equations

Surprisal is `s_t=-log2 p(x_t)` bits per token. Predictive entropy is `H_t=-Σ_i p_i log2 p_i`. One is the surprise of the observed token; the other is uncertainty before observing it. Mean token bytes `b_bar` converts model surprise to an approximate bits/byte rate. That global average is not exact token-specific byte accounting.

The empirical rate uses fixed byte blocks, zlib length minus 11 bytes, and empirical zero-order entropy H₀. It is a heuristic compression estimate: subtracting fixed framing and taking empirical H₀ does not create a certified finite-sample coding upper bound for every document. A short finite sample can be unrepresentative of its source. Model cross-entropy also depends on calibration and domain.

With a prefix sum `P_t=Σ_{j<t} e_j`, any window sum is `P_b-P_a`, O(1) after O(L) preprocessing. Summing a 24-token surprise region recognizes a multi-token ID that a single-token maximum can miss. Flanking means exclude nearby tokens so an isolated high-entropy item can have low ambient surroundings. Taking the minimum of left/right rates favors preservation near clean text but can leave noise-transition leakage.

Intrinsic scores include:

$$F_{bi}=M_2^2h_2(p_{(2)}/M_2),\quad F_{oligo}=M_4^3H(P_{top4}/M_4)/\log_2 4,$$
$$R_t=\max(s_t-4,0)/\max(H_t,0.25).$$

The code gates fork scores by entropy ≤3.8 bits and second probability ≥0.10, suppresses noise, applies calibration guards, and uses many thresholds/bonuses to choose spans. Two equally likely options can be a meaningful polarity decision or merely a stylistic punctuation choice. Distribution concentration is a proxy, not proof of meaning. The quoted +0.0415% overhead uses an analytical FLOP estimator; top-k selection, transfers, quantiles, Python work and memory bandwidth can have different wall-time impact.

## Trust-region formula, derived

Materializing `B_m A` would require a `d_out*d_in` dense tensor. Instead:

$$\|sB_mA\|_F^2=s^2\operatorname{tr}((B_mA)^\top B_mA)
=s^2\operatorname{tr}(AA^\top B_m^\top B_m).$$

Compute two r×r Gram matrices. Their elementwise product sum equals the trace because the Gram matrices are symmetric. Cost is O(r²(d_in+d_out)), with O(r²) intermediate storage. If the norm is n>rho, multiply both factors by `sqrt(rho/n)` so their product scales by `rho/n`. The code uses rho=0.15 after steps and 0.97*rho before packing for quantization headroom. The independent experiment compares this calculation with a dense norm.

This is a norm projection, not a classical trust-region optimization solver with a local model acceptance criterion. The label describes the bounding intention. The implementation also returns zero for a nonfinite norm estimate; that branch is not a guarantee that nonfinite adapters are repaired.

## Capacity: why no finite memory can remember everything

A B-byte register has at most `2^(8B)` distinguishable states. M independent binary facts have `2^M` possible configurations. If M>8B, at least two different fact sets share a register state. A query about a bit on which they differ must fail for one case unless there is external information. This pigeonhole argument requires no assumptions about Transformers.

For a stationary source with entropy rate H bits per token, `LH≤8B` suggests an asymptotic lossless budget scale `L≈8B/H`. This is not a sharp per-document boundary nor a certificate that the implementation achieves an optimal code. If H is bits per **byte**, L must be source bytes; a tokenizer conversion is required. With side information, a biased query distribution, allowed distortion, or external retrieval, the relevant information requirement changes.

The biological analogy and low empirical code entropy do not remove this bound. Even highly repetitive source can hide one independent critical decision per function. Worse, noise may be query-relevant. A score-based spill alarm is not an exact estimator of the information-theoretic cliff.

For approximate answers to independent bits, the bound can be strengthened. Let X contain M independent fair bits and R be the B-byte memory. If bit i can be recovered from R with error probability delta_i, binary conditional entropy is at most `h2(delta_i)`. Subadditivity and concavity give `H(X|R) <= sum_i h2(delta_i) <= M h2(delta)` for mean error delta. Therefore:

$$8B\ge H(R)\ge I(X;R)=M-H(X\mid R)\ge M[1-h_2(\delta)].$$

This is a random-access memory capacity argument under explicit independent-fact/query assumptions, not a certificate for source-code salience. It explains why allowing small average error still cannot preserve arbitrarily many independent decisions with fixed finite state. External retrieval changes the assumptions by providing additional information.

The paper motivates a 90/10 split using reverse-water-filling. An optimum in a rate-distortion model depends on a source spectrum, distortion measure, and query distribution. The code hardcodes a configurable cap and does not solve that optimization or establish that 90/10 is universally optimal.

For example, an idealized independent Gaussian source with variances lambda_i and squared-error distortion gives `D=sum_i min(lambda_i,theta)` and `R=0.5 sum_i max(0,log2(lambda_i/theta))` at water level theta. Large-variance directions get more bits; low-variance directions can be discarded. This illustrative model does not identify which binary predicate or exact ID matters in a future question, nor imply a fixed episodic/adapter split without a fitted source/query model.

## Accuracy, KL and confidence

`KL(P_full || P_cls)=Σ_i P_full(i) ln(P_full(i)/P_cls(i))` compares a single predictive distribution. Zero implies equality at that evaluated point. A small value does not establish equality of an entire generated sequence or correct task answers; generation can diverge and then condition on different tokens. A truncated answer normalizer can also accept a substring while full prose differs.

For zero observed failures in n independent trials, a one-sided 95% upper bound on failure probability is `1-0.05^(1/n)`: roughly 17.1% for n=16, 63.2% for n=3, and 1.49% for n=200. These bounds already assume representative independent trials; the repository's shared synthetic templates make that assumption optimistic. Zero failures in a tiny suite is encouraging evidence, not a universal soundness proof.

## Amortization and fallback

Let C_cls include compression and materialization, C_std standard prefill, q_cls/q_std warm query costs, and f fallback probability with average cost c_fb. For R queries:

$$T_{cls}=C_{cls}+R(q_{cls}+f c_{fb}),\quad T_{std}=C_{std}+Rq_{std}.$$

If `q_std>q_cls+f*c_fb`, break-even reuse is above `(C_cls-C_std)/(q_std-q_cls-f*c_fb)`. Otherwise latency never breaks even under these assumptions, though memory savings may still matter. The serving router's fixed threshold does not calculate these quantities. Include copy/materialization boundaries equally when comparing baselines.
''')

print('Authored fundamentals, architecture, and mathematical analysis.')

write('source-code-analysis/README.md', f'''
# Source walkthrough and navigation

All references below point to commit `{COMMIT}`. [The generated symbol atlas](symbol-atlas.md) lists every Python class/function/method with exact source ranges, docstrings, and call expressions. The atlas is mechanical navigation, not independent validation of its docstrings. This walkthrough explains the important behavior and challenges claims where needed.

## Configuration and exports

`CLSV2Config` is a mutable dataclass, not a serving-environment manager. Its post-init checks enforce minimum budgets, a ≤10% hippocampus fraction, permitted quantization-bit choices, and valid salience modes. Many tuning fields lack full range/type validation. Four trust/habituation controls are accessed by `getattr` in the neocortex and are not declared constructor fields; setting them requires adding attributes after construction. {ref('hybrid_cls_v2/config.py','CLSV2Config')}

`beta_entropy` is declared but has no runtime use in the inspected Python package. Check field references before treating every exposed knob as an effective tuning parameter. A normal register serialization roundtrip also omits several operational configuration fields, which revert to defaults on deserialization; the [persistence check](persistence.md) records this without modifying the payload.

Defaults are a 32 MiB budget, 1536 max retained tokens, 24 episodic spans, 256-token chunks, 32-token overlap, one TTT step **per active chunk**, rank cap 32, and hybrid salience. `__init__.py` exports aliases `IntrinsicSalienceConfig` and `IntrinsicSalienceProfile`, as well as the main engine, structures, and test model. It reports version 1.1.0 while root package metadata says 1.2.0. The nested package metadata also says 1.1.0. Pinning the Git commit is more reliable than these inconsistent version strings.

## Stage 1: routing and structure

`SiteRecord` uses character start/end offsets and optional snippets. `CandidateSpan` uses token offsets. Their distinction prevents a common indexing bug: slicing token arrays with character positions. `RoutingProfile` carries O(L) tensors and temporary lists from the routing pass into adaptation and selection. It is not stored in the final register. {ref('hybrid_cls_v2/router.py','SiteRecord')} {ref('hybrid_cls_v2/router.py','CandidateSpan')} {ref('hybrid_cls_v2/router.py','RoutingProfile')}

`DocumentSalienceExtractor.extract` reads lines, skips long low-whitespace/hash-looking lines, then prioritizes IDs, constraint clauses, headings, metadata and numeric facts. The patterns are mainly English-oriented; they are optional heuristics, not a general semantic parser. `SiteTableExtractor.extract` attempts Python AST parsing below 250,000 characters and always adds lexical extraction for supported code-like syntax. It activates document patterns when input appears to be prose. Both cap outputs after ranking. {ref('hybrid_cls_v2/router.py','DocumentSalienceExtractor.extract')} {ref('hybrid_cls_v2/router.py','SiteTableExtractor.extract')}

Python AST extraction walks functions/classes with a scope stack, recognizes literal returns, comparisons in branches/assertions, string assignments with high-entropy-looking contents, and uppercase constants. Non-Python extraction relies on regexes and line rules. Function signatures and guards receive names that later support caller-supplied spill queries. This is source anchoring, not program execution or a proof of what the code does. {ref('hybrid_cls_v2/router.py','SiteTableExtractor._extract_python_ast')} {ref('hybrid_cls_v2/router.py','SiteTableExtractor._extract_lexical')}

`_build_offset_index` turns supplied monotonic offsets into start/end arrays; `_char_to_tok_span` performs binary search and optional padding. Without offsets it proportionally maps character positions into tokens, which can drift. The piece-alignment fallback lives in benchmark utilities rather than automatically inside the engine. It decodes pieces, buffers replacement-character fragments, searches near a cursor, and has fallbacks: its tested alignment is not a universal proof for every tokenizer or Unicode normalization scheme. {ref('hybrid_cls_v2/router.py','_char_to_tok_span')} {ref('benchmarks/reproduce_o1_kvcache.py','_build_piece_aligned_offsets')}

`AmbientSurprisalRouter.route` makes local chunk forwards with no incoming past state. It records observed next-token surprise and predictive entropy; overlap supplies some local history. It infers text from printable byte tokens if needed, estimates empirical bpb, computes flanking means with prefix sums, derives `is_noise`/`neo_gate`, then extracts candidates according to salience mode. Hidden summaries are pooled from routing chunks; despite initialization docstrings, the pooling is not explicitly restricted to non-noise tokens. {ref('hybrid_cls_v2/router.py','AmbientSurprisalRouter.route')}

The empirical helper scans UUID/hex regexes when source bytes are available even in `intrinsic` mode. `semantic_salience.py` itself is regex-free, and intrinsic mode skips the structural extractor, but **the full engine path is not literally regex-free** in that case. The independent instrumentation counts this call. {ref('hybrid_cls_v2/router.py','_compute_empirical_bpb')}

## Intrinsic semantic salience

`compute_distribution_salience` consumes `[tokens,vocab]` distributions and observed targets. It computes entropy/surprisal, top-2/top-4 masses, bimodal/oligomodal fork scores, and a violated-expectation ratio. The observed token is still necessary for surprisal; the method does not infer importance only from distribution entropy. {ref('hybrid_cls_v2/semantic_salience.py','compute_distribution_salience')}

`build_signals_from_per_token` copies signals to CPU, estimates calibration from average bpb relative to log2 vocabulary, computes cold-start-safe baselines and window sums, and gates fork/violation scores. `extract_candidates` finds bounded numbers of peaks in macro, violation, micro, and fork channels, expands spans with short-gap bridging, adds context padding, and merges overlapping spans. It uses explicit thresholds, score weights and caps. The word *minimal* does not imply a parameter-free algorithm. {ref('hybrid_cls_v2/semantic_salience.py','MinimalSemanticSalienceExtractor.build_signals_from_per_token')} {ref('hybrid_cls_v2/semantic_salience.py','MinimalSemanticSalienceExtractor.extract_candidates')}

`merge_intrinsic_and_plugin_candidates` starts with plugin spans, merges sufficiently overlapping intrinsic spans with a score bonus, preserves the plugin symbol, sorts, and truncates. A capped candidate set can omit facts before the spill boundary sees them. Hash-like canonical intrinsic span names are not automatically the semantic identifiers a user will put in a question. {ref('hybrid_cls_v2/semantic_salience.py','merge_intrinsic_and_plugin_candidates')}

## Stage 2: adaptation and packing

`discover_lora_targets` accepts actual `nn.Linear` modules with supported leaf names, reverses traversal order to favor deeper layers, and records widths. Unusual projection names or quantized wrapper classes need verification; the phrase *any causal LM* is broader than this detection rule. `plan_neocortex_budget` searches descending rank, then a rank-one subset under tight budgets. {ref('hybrid_cls_v2/neocortex.py','discover_lora_targets')} {ref('hybrid_cls_v2/neocortex.py','plan_neocortex_budget')}

`enforce_fp32_routers` finds `gate`/`router` leaf modules, promotes supported floating weight/bias tensors, and permanently wraps `forward` to disable autocast there. This is idempotent but modifies the shared model's runtime behavior. It is not covered by the otherwise temporary adapter-hook cleanup. {ref('hybrid_cls_v2/neocortex.py','enforce_fp32_routers')}

`AmortizedHypernetInit.initialize` seeds random A factors. If pooled summary width equals a target's output width, B gets a small normalized-summary direction; otherwise B is zero. No trained hypernetwork weights are loaded. {ref('hybrid_cls_v2/neocortex.py','AmortizedHypernetInit.initialize')}

`NeocortexFastWeights.apply_adapters` installs forward hooks that compute `linear(linear(x,A),B)*scale`, adding the delta to module outputs. A `finally` block removes hooks. Concurrent requests on one model can still overlap hook lifetimes; exception-safe cleanup alone does not provide concurrency isolation. {ref('hybrid_cls_v2/neocortex.py','NeocortexFastWeights.apply_adapters')}

`prefill` can return zero state for unsupported targets, very short input, or fully shed noise. Otherwise it unpacks/decays old state or initializes new factors, counts active chunks, scales learning rate, freezes base parameters, creates AdamW state, skips/damps repetitive or low-loss chunks, computes gradients and norm bounds, restores base gradient flags, then packs. The shingle set is temporary and capped at 4096; once full, novelty estimates for unseen shingles do not become a complete history. {ref('hybrid_cls_v2/neocortex.py','NeocortexFastWeights.prefill')}

`PackedNeocortex` stores a flat int8 tensor plus scales and a budget plan. `unpack` recovers floating A/B factors, with effective adapter scale folded into B's scale. `_pack_adapters` calls `_quantize_int8_sym` regardless of the `fp8` label. Binary roundtrip methods serialize module metadata and tensor payloads deterministically. {ref('hybrid_cls_v2/neocortex.py','PackedNeocortex')} {ref('hybrid_cls_v2/neocortex.py','NeocortexFastWeights._pack_adapters')}

## Stage 3: episodic selection, quantization, and updates

`quantize_tensor_kv` and `dequantize_tensor_kv` implement per-row symmetric integer quantization and nibble packing. `SessionKVCache.materialize_for_query` creates fresh floating tuple tensors or clones raw objects to avoid query mutation of the saved snapshot. General object cloning/measurement assumes traversable cache structures; it is not a compatibility contract with every future cache class. {ref('hybrid_cls_v2/hippocampus.py','quantize_tensor_kv')} {ref('hybrid_cls_v2/hippocampus.py','SessionKVCache.materialize_for_query')}

`PackedHippocampus` holds fixed-capacity uint8/int32 tokens, int32 valid length, and spill boundary. It does **not** preserve a per-span provenance table, original offsets, or source versions. `active_tokens` converts its active slice to long integers. {ref('hybrid_cls_v2/hippocampus.py','PackedHippocampus')}

`select_and_pack` first keeps all non-noise tokens if they fit. Otherwise it reserves a recency tail, greedily selects candidates by score with overlap checks, records selected critical/irreducible evictions, sorts chosen spans chronologically, inserts separators, appends tail, and truncates to capacity if needed. The separator between selected spans and tail is not included in its per-span accounting. The independent boundary case shows an accepted critical span clipped during final truncation without spill. {ref('hybrid_cls_v2/hippocampus.py','HippocampusEpisodicStore.select_and_pack')}

`merge_diff_pack` builds a new diff pack, conservatively merges filter/stats, then concatenates base and diff tokens when possible. Under critical overflow it keeps a prefix of base tokens and a prefix of diff tokens. It can cut an old anchor without recording the old symbol, because span provenance is gone; the additional edge check reproduces this. It records a generic diff-overflow symbol only in a particular new-diff truncation branch. {ref('hybrid_cls_v2/hippocampus.py','HippocampusEpisodicStore.merge_diff_pack')}

## Stage 4: spill policy

`WholeSymbolSpillBoundary` holds a fixed byte array and four float32 stats. Insertion updates bit positions, approximate count, dropped score and saturation fuse. Count is approximate because membership false positives suppress some increments; merging counts can double-count repeated symbols. `evaluate` escalates for saturation, a query-symbol hit, or accumulated dropped score ≥48 by default. Otherwise it reports noise shed for a sufficiently noise-dominant stream with no evictions, or within capacity. {ref('hybrid_cls_v2/spill_boundary.py','WholeSymbolSpillBoundary.add_evicted_symbol')} {ref('hybrid_cls_v2/spill_boundary.py','WholeSymbolSpillBoundary.evaluate')}

The Bloom guarantee concerns correctly inserted symbol keys. It does not certify candidate discovery, source selection, tokenizer alignment, update correctness, or generated-answer truth. `query_symbols` are supplied by the caller; there is no general query-to-identifier resolver. The Rust filter is a separate reference implementation using a different index construction, not a Python extension wired into routing.

## Engine, models, and benchmark code

The [architecture guide](../architecture/README.md) traces `prefill`, `update_diff`, `materialize_session`, and `query` and separates flagging from actual fallback. Register serialization is a custom binary format rather than pickle. Identity verification is a functional interface check, not a substitute for authorization, encryption, correct tenant cache keys, secret management or concurrency controls. No cryptanalytic attacks are part of this investigation.

`model_forward` dispatches to custom `forward_with_kv`, then an HF-style interface, then a plain model fallback after `TypeError`. Catching `TypeError` broadly can conceal an internal model error and retry a different calling convention. The HF branch does not explicitly forward the supplied `pos_offset`; it relies on the model/cache implementation. {ref('hybrid_cls_v2/model_compat.py','model_forward')}

The mini-model includes RMSNorm, RoPE, GQA, a recurrent-shaped block, dense-computed masked MoE experts, residual layers and a language head. Its so-called DeltaNet block explicitly forms a `[T,T]` intra-chunk similarity matrix and uses an averaged outer-product recurrent update with decay. This is a scaffold, not a faithful optimized Gated DeltaNet kernel. Its recurrent cache semantics change with chunk boundaries; the edge experiment tests this while showing an all-GQA version agrees across chunk partitions. {ref('hybrid_cls_v2/model_compat.py','GatedDeltaNetAttention.forward')} {ref('hybrid_cls_v2/model_compat.py','SparseMoEMLP.forward')}

`reproduce_o1_kvcache.py` tests byte accounting, selected marker retention, deterministic marker verdicts and noise/overload gates. `eval_generative_parity.py` is older: the full branch recomputes full context every decode step, the CLS branch repeatedly queries a growing query string, and escalated predictions are replaced by full outputs before agreement/KL aggregation. `bench_generative_suite.py` has improved incremental cached generation, multiple domains and raw-versus-E2E code scores. Read the [benchmark audit](../limitations/claims-and-benchmark-audit.md) before interpreting speed or parity. {ref('benchmarks/eval_generative_parity.py','run_eval')} {ref('benchmarks/bench_generative_suite.py','greedy_generate_cls_v2')}

## Source reading exercises

Trace the `neo_gate` tensor from construction to the TTT weighted loss. Trace a `SiteRecord` through character/token alignment into selection and an evicted symbol. Compare `register.exact_bytes()`, `len(register.serialize())`, and `measure_physical_tensor_bytes(session)`. Finally, find exactly where full-context source becomes available after spill: it is a caller concern, not hidden inside `CLSV2Register`.
''')

write('repository-breakdown/dependencies-and-execution-review.md', f'''
# Dependency and execution review

The upstream repository was read before its Python entry points were executed. AST indexing parsed source without importing it. The reviewed CPU paths import PyTorch/NumPy and local modules, create synthetic text/tensors, run model forwards/backwards, and write selected output files. They do not fetch model weights in dry-run mode. GPU paths are separate and can fetch models and adapters.

| Surface | Declared or observed dependency | Investigation treatment |
|---|---|---|
| Root build | setuptools ≥68 | Read pyproject; avoided editable install so checkout stays clean |
| Core runtime | torch ≥2.2, numpy ≥1.24, Python ≥3.10 | Installed CPU wheels into analysis `.venv`; imported sibling checkout through PYTHONPATH |
| Upstream tests | pytest ≥8 | Ran all 34 with third-party pytest autoload disabled |
| GPU extra | transformers ≥4.45, accelerate ≥0.34 | Not needed for synthetic CPU paths; not installed for a 35B run |
| GPU optional loaders | unsloth, bitsandbytes, peft and model-specific code | Inspected imports/loading branches; not executed |
| Rust helpers | standard library, edition 2021 | Cargo unavailable on host PATH; source inspected, tests not run |
| Figure generator | Python stdlib, optional rsvg-convert | Static SVG generation only, output redirected into analysis |
| Paper build | pdflatex, bibtex, TeX packages, Make | Not a CPU benchmark; original PDFs parsed; LaTeX/bibliography checked structurally |
| Analysis measurement | psutil | 50 ms RSS sampling, process+descendants |
| Analysis document inspection | pypdf, fonttools | Read supplied PDFs; fonttools resolved initial font warnings |
| Demo verification | playwright with installed Chrome/Edge | Headless local-file checks; no browser download required |

The environment is an isolated dependency environment, **not an OS security sandbox**. The CPU entry points ran as the normal user after inspection. This distinction matters for any third-party project. The networked wheel installations used package registries; model/dataset downloads were not performed.

The first clone attempt could not resolve github.com under restricted network execution. An approved network-capable retry succeeded. An initial single-index install attempt failed because pytest was not on the PyTorch CPU wheel index. Installation was split between the CPU torch index and the default package index and then succeeded. These setup failures are recorded in [setup notes](../experiments/setup-and-failures.md); they are not upstream test failures.

Root and nested packaging versions disagree (1.2.0 versus 1.1.0), runtime `__version__` is 1.1.0, Rust manifest says 1.0.0, and documents mention several historical release labels. Lower-bound dependencies are not a locked reproducible GPU environment. The analysis captures the actual CPU versions, hardware, commands and commit. {ref('pyproject.toml')} {ref('hybrid_cls_v2/pyproject.toml')} {ref('hybrid_cls_v2/__init__.py')}

`docker/Dockerfile.gpu` starts from an NGC PyTorch image, apt-installs build tools, and pip-installs minimum-version kernel/transformer packages with no immutable complete dependency lock. Its advertised throughput improvements are comments/projections, not checked-in measurements produced by building the image here. CI runs Ubuntu/Python 3.11, CPU tests, demo and dry-run benchmarks, plus separate Rust tests. The local investigation ran Windows/Python 3.12.10. {ref('docker/Dockerfile.gpu')} {ref('.github/workflows/ci.yml')}

The license files are custom `LicenseRef-MITNC-1.0` text with an excluded-party restriction. Treat the exact license file as part of adoption review; the name is not equivalent to the standard MIT license. This report describes the repository contents and does not resolve legal applicability. Upstream notices are retained alongside copied author receipts/assets.
''')

write('limitations/claims-and-benchmark-audit.md', f'''
# Claim audit: which result means what?

Evidence labels: **local** means executed in this investigation; **source-derived** means inferred from the pinned implementation; **author-reported** means present in checked-in documentation/JSON but not independently reproduced on its hardware; **unverified** means the necessary artifact/environment is missing. Neither a GitHub receipt nor a passing unit test independently authenticates a historical GPU run.

## Major claim ledger

| Claim | Evidence and assessment |
|---|---|
| O(1) cold serving register | Locally reproduced at 4k/16k/64k/128k with exactly 65,276 tensor bytes on the synthetic model, fixed config. Source supports bounded packed tensors. This is not total serving memory or peak prefill memory. |
| ≤10% hippocampus, ≥90% neocortex | ≤10% is a payload cap. ≥90% describes allocation, not actual occupancy. Local default 32 MiB allocation uses only 63,592 adapter bytes on the mini-model. |
| 27.19 MiB on a 35B model | Author JSON reports 28,515,492 bytes. No 35B checkpoint was loaded locally. |
| 47.07× / 1,205× compression | Arithmetic is consistent for 1.25 GiB hybrid FP8 KV / 32 GiB reference GQA BF16 KV divided by 28,515,492 cold bytes. The reference 35B architecture is different from the benchmark's hybrid model; warm adapters/cache and model memory are excluded from that denominator. |
| Flat 35.53 GiB GPU VRAM | Author-reported CUDA allocated-peak measurement across a particular structural run. Not independently reproduced; not device-total memory, host RAM, or hundreds of concurrent sessions. |
| Flat query latency | Local structural queries are roughly 6.6–7.4 ms across lengths on this CPU. A fixed K explains independence from original L. Query/generation length, cache copy, concurrency, device and fallback still matter. |
| 176.2 ms versus 341.3 ms | Two different author measurements: structural single query forward versus short-answer generative workload. They are not interchangeable. |
| Within 5% of full KV | Author p50s 341.263 / 324.493 ms give about 5.17% higher CLS latency, or a 0.951 speed ratio. This is approximately 5%, not a speedup. Local modern suite has CLS 85.419 ms versus 73.591 ms. |
| 100% generated parity | Author hybrid results cover small synthetic short-answer suites. Code raw score is 75%; 100% E2E uses flagged full-context fallback. Local untrained-model dry run has 0% task accuracy for both baselines and does not reproduce trained-model quality. |
| 100% RULER | Code constructs a RULER-style NIAH/multi-hop subset with four probes per length, not the complete official RULER benchmark. Pure intrinsic author receipt has 9/16 raw hits over four lengths. |
| Universal zero-regex intrinsic mode | Standalone semantic module is regex-free and plugins can be disabled. Full router still invokes empirical UUID/hex regex scanning when source bytes are available; independently instrumented locally. |
| Zero silent failures / fail-closed | Local overload tests flag expected cases. Independently constructed selection and incremental-merge boundaries silently lose critical text without spill. General soundness is not established. |
| INT4/INT8 session KV | Tuple caches implement quantization. Structured HF cache objects take a native raw-clone fallback. The label `bits=4` is not evidence every active cache tensor is 4-bit. |
| INT8/FP8 fast weights | Both labels currently call the INT8 quantizer. Independent `fp8` configuration yields `torch.int8` payload. |
| Learned hypernetwork initialization | Source implements seeded random A and a small pooled-hidden-direction B initializer, not a trained hypernetwork. |
| O(L) prefill | Plausible model-forward scaling for fixed local chunk size. O(L) profile memory remains; extraction/sorting, supplied sites, vocabulary and model size require explicit assumptions. Analytical FLOPs are not measured hardware FLOPs. |
| O(diff) updates / 16.16× faster | Local small append updates complete and can be faster than full CLS prefill. Author speedup compares against full CLS compression on specific data, not necessarily conventional cached prefill. O(B) fixed-state work remains; replacements/deletions are not implemented. |
| 0/200 Bloom FPR | Clean structural receipt has empty filter (fill=0). Useful plumbing check; weak evidence for a loaded filter. Separate unit test inserts 40 items. Zero observations do not prove a universal zero rate. |
| 650 warm sessions on L40S | Projection from cold state is insufficient. Floating adapters, episodic caches, workspace, allocator and model memory must be measured under concurrency. |
| 16 GiB laptop / 128k context | Smaller chosen model may benefit. Compressing context does not fit a 35B model's weights into 16 GiB; the cited GPU run allocates about 35.53 GiB. No laptop pretrained-model quality/throughput reproduction here. |
| Toy Pareto dominance / 24/24 six-domain ablation | Tables/constants are present, but the full trained 10.72M model, original corpora/splits/training pipeline and raw 1,732-record study are not in this 58-file checkout. Tests with constructed probabilities validate mechanics, not that original empirical study. |

## Historical receipts and their scope

[Structural receipt]({BASE}benchmarks/results/l40s_qwen4_35b_results.json) reports six gates with planted code markers. Its verifier uses `contains_text_span` and marker-based `HOLDS`/`DISPROVEN` decisions after calling the model; the logits do not determine these verdicts. Ground-truth fallback can search the original source. This measures extraction and routing fidelity, not autonomous code reasoning. {ref('benchmarks/reproduce_o1_kvcache.py','cls_v2_verify_probe')}

[Hybrid generative receipt]({BASE}benchmarks/results/l40s_generative_parity_results.json) reports 100% RULER-style and document results, 75% raw code results and 100% fail-closed E2E code results. In Suite B, flagged CLS results are replaced by the full baseline's normalized answer in the E2E score. Full-context correctness is the fallback's property, rather than proof that the compressed representation knew the answer. {ref('benchmarks/bench_generative_suite.py','run_suite_b_code_qa')}

All four clean and all four defect code probes in that checked-in receipt have `escalated=true`: **all 8 E2E code answers use the full-context substitution**, even though 6/8 raw answers were also correct. The stored CLS latency fields time compressed generation; they do not report a separately measured compressed-plus-fallback end-to-end service latency. Suite D also reports a 93,878,000-byte native session cache, about 89.53 MiB, beyond the headline cold register. These fields materially limit cold-byte-only memory and latency interpretations.

[Pure intrinsic receipt]({BASE}benchmarks/results/l40s_pure_intrinsic_results.json) reports raw RULER-style accuracy 50%, 75%, 50%, 50% for 4k/16k/32k/64k: 9/16 overall. The paper describes 16/16 E2E after seven flagged cases, but Suite A's stored raw score and code do not report a separately executed E2E fallback answer field like Suite B. Distinguish a proposed serving substitution from a measured compressed accuracy. This receipt also includes useful original/flipped French/SQL controls and successful author-reported document results; it should not be omitted from the evaluation.

The 35B model is named and pinned by authors at `gr0010/Qwen4-35B-A3B-TableFree@da45ea60c49a25fa8c31a6642eba17f201ae9544`. The external model revision page was inaccessible to the web tool in this investigation. That is an access limitation, not evidence the checkpoint is invalid. Its weights, model provenance, exact kernel behavior and GPU results remain unverified locally.

## Benchmark methodology problems to understand

The older parity evaluator recomputes full original context for every generated token while the CLS side repeatedly queries a growing query prefix. Its 3,070.834 ms versus 57.058 ms CPU p50 is therefore not a fair comparison against resident conventional KV serving. It also substitutes full outputs and logits for flagged cases before calculating agreement and KL, which can make fallback look like raw compression parity. Its field `multi_token_exact_agreement` is token-position agreement, not the fraction of complete outputs that match. {ref('benchmarks/eval_generative_parity.py','_greedy_generate_full_kv')} {ref('benchmarks/eval_generative_parity.py','run_eval')}

The newer suite uses incremental full KV snapshots and CLS generation. Full cache cloning/moving occurs before its timed decode loop; CLS materialization-for-query is included in its reported total. That boundary can be a legitimate warm-resident baseline, but must be explained and made consistent with the proposed deployment. Both paths clone state to isolate probes; this is not continuous-batching throughput. {ref('benchmarks/bench_generative_suite.py','greedy_generate_full_kv')} {ref('benchmarks/bench_generative_suite.py','greedy_generate_cls_v2')}

The answer normalizer strips thinking tags/prefixes, examines the first nonempty line, extracts numbers or booleans, and accepts a token-boundary occurrence of an expected ID/string on that line. Thus its *exact match* is normalized short-answer matching, not necessarily byte-identical generated text. {ref('benchmarks/bench_generative_suite.py','normalize_and_match_answer')}

For the generative 64k example, dividing an approximately 1,449 MB full cache by a 27.19 MiB cold register must first convert both to bytes: about 50.8×, not 53.3×. A mixed MB/MiB numerical division is not a unit-consistent compression ratio. Separately, the structural benchmark's `compression_vs_model_fp8` divides by actual register bytes, while `compression_vs_35b_fp8/bf16` divides by the nominal budget. The modern measured full-cache payload and the structural projected FP8 full-attention-only payload also include different precision/state assumptions.

The `silent_false_passes` counter partly checks whether a function symbol is retained or a spill flag is raised; it is not a complete independent adjudication of every wrong generated positive answer. The synthetic tests are valuable regression cases but too small and template-dependent for broad safety claims. [RULER's original paper](https://arxiv.org/abs/2404.06654) specifically distinguishes simple retrieval from more comprehensive long-context understanding.

## Novelty assessment

Source-supported contribution: a concrete combination of noise-gated online LoRA, multiple probability-shape salience signals, selected-token episodic memory, once-per-session cache construction, bounded payload planning, norm/habituation controls, and explicit escalation policy in a small inspectable package. The deterministic span/Bloom interfaces make that combination easy to experiment with.

LoRA, online adaptation, fast weights, dual-memory inspiration, cache quantization, span selection, Bloom filters and norm clipping have substantial prior art (see [comparison](../competitor-analysis/README.md)). This investigation does not establish first invention, patentability, Pareto superiority over current serving systems, or a general semantic-compression theorem. A fair claim is an interesting systems prototype with reproducible CPU structural behavior and author-reported small GPU demonstrations, plus material correctness and serving gaps.
''')

write('limitations/production-and-security.md', f'''
# Production readiness, correctness, and defensive engineering

## Reproduced correctness gaps

**F-01: Selection assembly clips a selected critical span.** With capacity 64, a 48-token critical span and 16-token recency tail pass the selection budget, then a separator creates 65 tokens. The final `assembled[-token_cap:]` drops the first token of that span. The filter is empty and status remains `WITHIN_CAPACITY`. Reproducer: [independent_checks.py](../experiments/independent_checks.py), result `selection_separator_boundary` in [independent.json](../benchmark-results/independent.json). Fix direction: account for every separator and revalidate final retained critical ranges before committing selection. Add a boundary regression, rather than merely enlarging defaults. {ref('hybrid_cls_v2/hippocampus.py','HippocampusEpisodicStore.select_and_pack')}

**F-02: Incremental merge can discard an old anchor silently.** The cold store has raw compacted tokens but no per-span provenance. A critical new diff can truncate the old token buffer prefix and lose an old trailing anchor without registering that old symbol as evicted. The [edge check](../experiments/edge_checks.py) constructs this directly, with result [edge-checks.json](../benchmark-results/edge-checks.json). Fix direction: preserve bounded span/version metadata and perform span-aware eviction with explicit overflow recording. {ref('hybrid_cls_v2/hippocampus.py','HippocampusEpisodicStore.merge_diff_pack')}

**F-03: Cached sessions can be stale.** A second `get_or_create_session` call with the same string key and new context returns the existing session. The local check retains `VALUE = 10` after requesting `VALUE = 99`. The API requires callers to manage identity/invalidation, but does not enforce the requirement. Fix direction: include tenant, repository revision, model revision, tokenizer identity and configuration version in cache keys; validate metadata on hits and invalidate atomically. {ref('hybrid_cls_v2/serving_router.py','HybridServingRouter.get_or_create_session')}

**F-04: Updates preserve contradictory old text.** A change from `x >= 5` to `x > 5` leaves both predicates in episodic tokens in the independent test. This is memory accumulation, not patch application. Decide whether inputs mean append-only history, authoritative replacement, or actual source patches, and implement deletion/version semantics accordingly.

**F-05: Labels overstate implementation scope.** The full intrinsic router still runs an empirical UUID/hex regex, and `fp8` payloads are int8. These matter for reproducibility and integration even when outputs are useful. Fix the behavior or narrow the documentation/configuration names.

**F-06: Operational configuration is incompletely persisted.** Ordinary serialize/deserialize restores the tensor payload but changes omitted custom fields back to defaults, including intrinsic→hybrid salience, chunk size/overlap, learning rate, rank cap and tail fraction in the focused functional check. This can change later operations when callers reconstruct an engine from the restored configuration. Preserve a versioned complete operational configuration, and explicitly test its roundtrip. See [configuration-roundtrip.json](../benchmark-results/configuration-roundtrip.json). No modified payload or cryptographic probing was used.

## Source-derived serving risks

Forward hooks are registered on a shared model and active adapter tensors are captured in those hooks. Overlapping request contexts can install multiple adapter sets; training also toggles base `requires_grad` flags. No lock or adapter-aware request scheduler protects these mutations. A single-threaded demonstration does not establish concurrent tenant isolation. Isolate model execution or implement an explicit adapter-aware batched layer; test overlapping lifetimes before serving multiple tenants. {ref('hybrid_cls_v2/neocortex.py','NeocortexFastWeights.apply_adapters')}

The FP32 guard permanently wraps supported router forwards. Compilation, graph capture, tensor-parallel partitioning, quantized module wrappers and offloaded/sharded models may behave differently. Supported `nn.Linear` names and a small mock cache are not broad interoperability validation. `model_forward`'s permissive dispatch and broad `TypeError` retry deserve explicit capability checks. Establish model/cache contracts instead of assuming every forward accepts the same state.

Core query returns logits even on spill. Enforce the decision at the application boundary before presenting an answer. The serving router only handles flagged spill; despite its docstring, unexpected exceptions are not caught and transparently retried. Catching every exception is also not automatically desirable: define which failures may fall back, resource budgets, circuit breakers, and observability.

Full fallback needs original context and can exceed memory/latency budgets. If a compressed service promises strict memory caps but falls back on the same constrained device, it can fail precisely under overload. A real deployment needs an external source store and a separate retrieval/exact-processing path with admission control. Track fallback rate and its cost instead of merging fallback correctness into a single compression score.

The LRU is bounded by session count, not physical bytes. Floating adapters and episodic KV can dominate cold state. There are no admission limits based on workspace, generated length or source size, no cancellation/backpressure, and no distributed/sharded session-store protocol. A measured single-GPU p50 says little about p99 under concurrency or sustained arrival rates.

## Security engineering boundaries

The register's authentication/identity functions are not encryption, access control or an isolation boundary for a shared process. Episodic tokens can contain exact sensitive source fragments; fast weights may encode sensitive information too. Protect cold artifacts, warm memory, logs and backups with normal storage permissions, tenant authorization and retention policies. Configure per-deployment secrets through established secret management, rather than treating a library default as deployment configuration. No work here attempts to defeat cryptographic primitives or the register's authentication mechanism.

Untrusted source controls what the system learns at test time. A content trust policy is needed for retrieved web pages, user documents or adversarial repository content. Norm bounds limit adapter magnitude, not prompt injection, answer correctness, data poisoning or authorization. The decision to discard minified or high-entropy text can also remove important build artifacts, identifiers, policy blobs, or source relevant to a security review.

Source text/token IDs/offsets must agree. Unicode byte/character differences, special tokens, subword decoding, inserted separators (token 0 for non-byte vocabulary), and loss of original positions can change meaning. Validate alignment roundtrips and boundary cases with the target tokenizer. Do not assert 'universal exact alignment' from one slow-tokenizer test.

## Operational acceptance gates

Before an experimental deployment: fix F-01/F-02; define update semantics; enforce source/model versioning; implement serialized or explicit adapter execution; measure cold/warm/peak memory separately; validate the real cache type's quantization path; compare with a fair resident-KV baseline; run independent held-out tasks including missing facts, conflicting clauses and random exact bindings; record raw and fallback-assisted quality separately; and test SLOs under load.

Use a shadow rollout with sampled full-context comparisons and bounded source retention. This is an engineering proposal, not a completed production certification. The appropriate adoption state at this commit is **research/controlled prototype**, with potentially useful memory ideas but insufficient evidence for unsupervised high-assurance decisions.
''')

write('competitor-analysis/README.md', '''
# Alternative context-memory approaches

This is a mechanism comparison supported by primary papers, not a newly run competitive benchmark or an exhaustive 2026 market survey. Complexity refers to original context length with fixed architecture and stated budgets.

| Approach | What changes | Memory dependence | What it tends to preserve / lose | Relation to Hybrid CLS-v2 |
|---|---|---|---|---|
| Conventional full KV | Keep every past K/V | O(L) plus generated tokens | Full model context computation, subject to model's own reasoning limits | Accuracy reference; high memory coefficient |
| GQA / MQA | Share K/V heads | O(L), lower coefficient | Architectural tradeoff usually established by training/uptraining | Compatible base architecture, not context compression by itself |
| MLA | Cache compressed latent representation with specialized architecture | O(L), lower coefficient | Architecture-dependent reconstruction/readout | Requires a suitable model; compare native bytes fairly |
| PagedAttention/vLLM | Page allocation and sharing | O(L) useful cache, less waste | Exact attention with improved allocation | Complementary memory management, not lossy semantic summarization |
| FlashAttention | Tile exact attention to reduce IO/intermediates | Persistent KV still O(L) | Exact attention with different kernel scheduling | Useful kernel acceleration, not constant-size document state |
| KIVI / KV quantization | Reduce precision of cached values | O(L), fewer bits | Approximate original cache tensors | Hybrid quantizes selected cache tuples too, but discards most original context |
| Sliding window / StreamingLLM | Keep recent window plus attention sinks | O(K) chosen cache bound | Recent continuation; arbitrary distant retrieval can be lost | Simpler no-gradient bounded baseline to test |
| H2O / SnapKV | Select cache entries based on attention importance/prompt observation | O(K) at fixed retention budget | Important selected context entries; query/distribution dependent | Direct retention competitors without online adapter optimization |
| Retrieval-augmented generation | Store source/index externally, retrieve by question | Source/index O(L); active context bounded by retrieved size | Source provenance, updates, exact retrieved fragments; retrieval can miss | Strong practical baseline for document/code assistants and fallback store |
| Summarization / gist tokens | Replace prefix with a short summary or learned latent | O(K) active state | Global gist; exact IDs/details can disappear | Low-cost candidate baseline and possible complementary layer |
| Mamba / recurrent / TTT layers | Train a model with fixed-size updateable state | Fixed recurrent state with capacity tradeoffs | Long-stream modeling, architecture-specific retrieval limitations | Different model design, not a universal post-hoc drop-in cache format |
| Hybrid CLS-v2 | Online LoRA + selected raw spans + cache materialization + alarm | Bounded cold/warm state for fixed model/config, O(L) prefill profile; external fallback may scale | Distributed adaptation and chosen exact spans; untracked facts can disappear | More integration work and adaptation cost, potentially better task-specific memory |

Primary references: [GQA](https://arxiv.org/abs/2305.13245), [DeepSeek-V2/MLA](https://arxiv.org/abs/2405.04434), [PagedAttention](https://arxiv.org/abs/2309.06180), [FlashAttention](https://arxiv.org/abs/2205.14135), [KIVI](https://arxiv.org/abs/2402.02750), [StreamingLLM](https://arxiv.org/abs/2309.17453), [H2O](https://arxiv.org/abs/2306.14048), [SnapKV](https://arxiv.org/abs/2404.14469), [RAG](https://arxiv.org/abs/2005.11401), [Mamba](https://arxiv.org/abs/2312.00752), [TTT layers](https://arxiv.org/abs/2407.04620), and [fast-weight/linear-attention equivalence](https://arxiv.org/abs/2102.11174).

## What a fair follow-up comparison should do

Pin a real model/tokenizer revision and target workload. Give every method the same hardware and comparable **total warm-session** memory budget, including adapter/cache overhead and host source if required. Separate cold prefill, activation/materialization, warm first-token latency, full-response latency, copy costs, throughput and fallback cost. Compare raw model quality before adding exact fallback, then evaluate the whole service with identical fallback resources.

Use full KV, a no-context baseline, sink+recent retention, attention-based eviction, KV quantization, and RAG over the same authoritative source as initial baselines. Match output length/stop conditions and report held-out exact-answer questions, broad reasoning, long-generation consistency, contradiction/replacement cases, multilingual text, and out-of-distribution code. Ablate TTT versus selected spans: a tiny adapter norm plus a few selected excerpts may explain most gains, and that must be measured rather than assumed.

No conclusion that Hybrid CLS-v2 is faster or more accurate than these alternatives is established by the local synthetic CPU measurements. Its novelty is in the concrete combination and policy interfaces; its strongest economic promise is reducing the state kept for reusable contexts, subject to quality and session-lifecycle validation.
''')

write('business-use-cases/README.md', '''
# Application fit and commercialization questions

These are conditional engineering opportunities, not market-size, revenue, or ROI estimates. No customer outcomes or pricing were verified.

## Persistent code assistant

A developer repeatedly asks about one repository. A cold packed state could be stored cheaply, materialized on demand and reused. Small append-only changes could avoid full re-compression. The source-of-truth repository must remain available for citations, missing details and fallback. Real edits delete and replace code, so update semantics and versioned invalidation are blockers. Compare with repository retrieval plus shared-prefix KV caching before adopting TTT.

Success metrics: correctness on changed predicates and exact identifiers; obsolete-fact rate after edits; fallback fraction; cold activation time; per-session RAM/VRAM; p95 interactive latency; cost per accepted answer. A memory reduction is commercially useful only if quality, prefill cost and operating complexity stay within the product's needs.

## Repeated questions over stable documents

Contracts, technical specifications or research bundles can support multiple questions per prefill. Selected exact IDs and clauses complement distributed adaptation. Provenance, paragraph boundaries and document versions need preservation. The current cold store omits per-span provenance, so users cannot receive authoritative citations merely from its internal memory. Any regulated or high-impact decision would need separate domain validation and human/source verification; no such suitability is established here.

## Many stored projects, few active projects

The most natural architecture may be a tiered store: many cold registers in host memory/disk, a smaller pool of activated sessions on GPU, and authoritative source in a repository/object store. This avoids assuming that hundreds of expanded sessions fit because hundreds of cold blobs do. Measure activation bandwidth, eviction churn and reuse distribution. A smaller cold artifact can benefit storage/cache transfer even if it does not improve warm latency.

## Edge deployment with a smaller base model

Bounded context state may help a local small model on a laptop. The cited 35B GPU footprint does not establish 35B operation on 16 GiB RAM. TTT adds CPU/GPU work and energy, and a small model's salience calibration can be weaker. Evaluate on the actual chosen model/device with source retained locally and an explicit fallback policy. No battery/energy claims can be made from these tests.

## Infrastructure component or research tooling

The clearest immediate use is an experimental memory-policy library: span/gate instrumentation, controlled adaptation studies, cache-accounting education, and benchmark development. The small source footprint and explicit structures are helpful. Turning it into a product requires concurrency-safe adapters, byte-budgeted session scheduling, versioned persistence, real model/cache compatibility, observability, deletion semantics, and stronger held-out evaluation.

## Economic model without invented numbers

For R queries, measure `compression + activation + R*(warm_query + fallback_probability*fallback_cost)` against `standard_prefill + R*standard_warm_query`, under equal quality and memory accounting. Add source storage, cache transfers, hardware occupancy, engineering/maintenance effort and failure handling. If compressed warm queries are slower and prefill is more expensive, speed alone may never break even; the value might instead be capacity or cheaper cold storage.

Commercial due diligence should verify license eligibility from the exact custom license, model weights' own license, artifact provenance, and maintenance/support expectations. The repository's labels and benchmark figures do not establish legal rights, an SLA or a production support commitment.
''')

print('Authored source walkthrough, audit, limitations, comparison, and use cases.')

roles = {
    '.github/workflows/ci.yml':'Ubuntu Python 3.11 CPU tests/demo/structural/parity CI and separate standard-library Rust tests.',
    '.gitignore':'Excludes Python/Rust build caches, local benchmark outputs and model-weight files.',
    'LICENSE':'Custom MIT-style license with excluded-party restriction; review exact text for adoption.',
    'README.md':'Public landing page, performance headlines, quickstart, model/GPU instructions, and API examples. Claims require scope separation.',
    'pyproject.toml':'Root setuptools package version 1.2.0, torch/numpy runtime dependencies, dev/GPU extras, pytest discovery configuration.',
    'docker/Dockerfile.gpu':'NGC-based image recipe installing build tools, optional compiled CUDA kernels, transformer/quantization stack and editable package.',
    'docs/ARCHITECTURE.md':'Author architecture explanation and information-theoretic motivation; useful roadmap, not independent verification.',
    'docs/PRODUCTION_VALIDATION.md':'Author validation tables and deployment caveats; historical results are author-reported.',
    'examples/quickstart_o1_memory.py':'Executable CPU smoke demo for flat cold bytes, random-noise shedding and overload spill.',
    'hybrid_cls_v2/__init__.py':'Public API exports and backward aliases; runtime version 1.1.0.',
    'hybrid_cls_v2/config.py':'Mutable configuration dataclass; fixed byte allocations, routing/adaptation thresholds and validation.',
    'hybrid_cls_v2/engine.py':'Coordinates compression/update/materialization/query; register/session/result dataclasses and tensor accounting/serialization interfaces.',
    'hybrid_cls_v2/router.py':'Structural code/document anchors, empirical compression/noise estimation, token alignment and chunk-based routing profile.',
    'hybrid_cls_v2/semantic_salience.py':'Standalone probability-derived salience signals, peak expansion, candidate merging and extraction APIs.',
    'hybrid_cls_v2/neocortex.py':'Target/rank budget planning, deterministic adapter initialization, gated LoRA TTT, norm bounds, packed weights and FP32 gate guard.',
    'hybrid_cls_v2/hippocampus.py':'Fixed token store, greedy episodic selection, incremental merge, tuple-cache quantization and raw structured-cache fallback.',
    'hybrid_cls_v2/spill_boundary.py':'Whole-symbol eviction membership and fixed telemetry; returns conservative policy decisions.',
    'hybrid_cls_v2/model_compat.py':'Forward-interface adapter, analytical FLOP estimates and random synthetic hybrid CPU model.',
    'hybrid_cls_v2/serving_router.py':'Heuristic length/reuse routing, caller-keyed LRU sessions, diff application and flagged full-context fallback.',
    'hybrid_cls_v2/pyproject.toml':'Nested package metadata version 1.1.0; alternative layout differs from root build.',
    'hybrid_cls_v2/README.md':'Older package-level overview and minimal API; less complete than root README.',
    'hybrid_cls_v2/CORE_ENGINE_QUAL.md':'Author historical CPU qualification tables and regression narrative; not this investigation\'s measurements.',
    'hybrid_cls_v2/LICENSE-MITNC-1.0':'Package copy of custom upstream license.',
    'hybrid_cls_v2/tests/test_hybrid_cls_v2.py':'13 core/structural regression tests: storage, replay, marker retention, Bloom, noise, roundtrip, compatibility and scaling.',
    'hybrid_cls_v2/tests/test_v020_incremental_and_router.py':'4 tests for repeated diff updates, noise no-op, serving LRU/routing/fallback and document salience.',
    'hybrid_cls_v2/tests/test_minimal_general_hippocampus.py':'8 tests for intrinsic probability-shape separation, controlled salience, budget packing and instrumented plugin-free flow.',
    'hybrid_cls_v2/tests/test_v040_generative_suite.py':'9 tests for incremental generation, mock HF cache, offsets/normalization, suite plumbing and norm/habituation controls.',
    'hybrid_cls_v2/rust_fast/Cargo.toml':'Edition-2021 library manifest, no external dependencies; no Python extension binding.',
    'hybrid_cls_v2/rust_fast/src/lib.rs':'Standalone safe Rust reference Bloom/window/flanking kernels and 3 unit tests; not wired into Python hot paths.',
    'benchmarks/reproduce_o1_kvcache.py':'Synthetic source generators, byte/token alignment, model loader/audit, analytical cache formulas and six structural gates.',
    'benchmarks/eval_generative_parity.py':'Legacy full-recompute-versus-compressed query generation and diff/routing report. Timing and substituted parity need care.',
    'benchmarks/bench_generative_suite.py':'Incremental cache generation and five synthetic suites: retrieval/multi-hop, code, documents, latency, intrinsic multilingual/SQL.',
    'benchmarks/results/l40s_qwen4_35b_results.json':'Author-reported structural 35B/L40S receipt; not independently authenticated or reproduced locally.',
    'benchmarks/results/l40s_generative_parity_results.json':'Author-reported hybrid 35B/L40S multi-suite receipt, including raw and E2E code accuracy.',
    'benchmarks/results/l40s_pure_intrinsic_results.json':'Author-reported pure-intrinsic receipt with retrieval misses plus document and polarity-control results.',
    'assets/generate_figures.py':'Standard-library SVG authoring with embedded historical defaults; optional rsvg-convert PNG export. Does not run benchmarks.',
    'paper/PAPER.md':'Readable author technical report with equations, history, performance tables and limitations; claims audited separately.',
    'paper/paper.tex':'LaTeX version of the author technical report; equations, figure references and bibliography keys.',
    'paper/references.bib':'Upstream bibliography; entries are author-supplied, not automatically externally verified.',
    'paper/Makefile':'TeX/BibTeX build and lightweight structural citation checks; Unix shell assumptions, clean targets not used.',
    'paper.pdf':'Root 18-page compiled author paper; byte-identical to paper/paper.pdf at inspected commit.',
    'paper/paper.pdf':'Second copy of the 18-page compiled paper; parsed and hashed, not independently typeset here.',
}

inventory = json.loads((ROOT/'sources/upstream-inventory.json').read_text())
maplines = ['# Complete tracked repository map', '', f'Commit `{COMMIT}`; {len(inventory["files"])} tracked files. All were read/hashed; source was AST-indexed, text/configuration was reviewed, PDFs parsed, and visual assets inventoried. This does not imply every historical claim was reproduced.', '', '| File | Size / lines | Responsibility |', '|---|---:|---|']
for x in inventory['files']:
    name=x['path']
    role=roles.get(name)
    if role is None and name.startswith(('assets/','docs/figures/')):
        fig = {'fig1':'Four-stage architecture diagram','fig2':'Historical VRAM/register scaling and latency plot',
               'fig3':'Historical toy-model Pareto comparisons','fig4':'Historical structural gate scorecard',
               'fig5':'Historical generative parity visualization'}.get(Path(name).stem[:4],'Published figure')
        role=fig+('; SVG source with text/layout, not experiment code.' if name.endswith('.svg') else '; PNG raster for paper/document inclusion.')
        if name.startswith('docs/figures/'): role += ' Documentation copy; check hashes for duplicates.'
    assert role, name
    size=f"{x['bytes']:,} B"+(f" / {x['lines']} lines" if 'lines' in x else '')
    maplines.append(f'| {ref(name)} | {size} | {role} |')
maplines += ['', '## Reading route', '', 'Start at config and engine, then router/semantic_salience, neocortex, hippocampus and spill_boundary. Read model_compat before interpreting CPU results. Read serving_router before assuming automatic production fallback. Finally inspect the structural verifier and both generative evaluators to understand what each score measures.', '', 'The machine-readable [inventory](../sources/upstream-inventory.json) contains exact sizes, line counts, and SHA-256 checksums. [Inspection coverage](../sources/inspection-coverage.json) records text, SVG, PNG, PDF and paper checks. Upstream figure-generation defaults include toy-study constants whose original REPORT.md/training artifacts are absent from this checkout.']
write('repository-breakdown/README.md','\n'.join(maplines))

atlas = ['# Python symbol atlas', '', 'Mechanically generated from the pinned source without importing it. Every defined Python class, method, function and nested callable is indexed, including tests and figure utilities. Source docstrings are not treated as verified claims. Call expressions below are syntactic references, not a dynamic call graph.', '']
for file in sorted({x['file'] for x in SYMS}):
    atlas += [f'## {file}', '', roles.get(file,'Figure/utility source.'), '', '| Symbol / range | Type | Calls (up to 10, alphabetical) |', '|---|---|---|']
    for x in SYMS:
        if x['file'] != file: continue
        calls = ', '.join('`'+c.replace('|','\\|')+'`' for c in x['calls'][:10]) or 'No calls in body'
        if len(x['calls'])>10: calls += f" (+{len(x['calls'])-10} in JSON index)"
        atlas.append(f"| [{x['name']} ({x['start']}–{x['end']})]({BASE}{file}#L{x['start']}) | {x['kind']} | {calls} |")
    atlas.append('')
write('source-code-analysis/symbol-atlas.md','\n'.join(atlas))

testlines=['# Test inventory and interpretation','','All 34 upstream Python tests were executed at the pinned commit. Names and source locations are indexed below; passing means the implemented assertions passed on this host, not that every natural-language claim in the test name was established.','','| Test | Location |','|---|---|']
for x in SYMS:
    if '/tests/' in x['file'] and x['name'].startswith('test_') and '.' not in x['name']:
        testlines.append(f"| `{x['name']}` | {ref(x['file'],line=x['start'])} |")
testlines += ['', '## What the test suite does and does not establish', '',
    'Core tests inspect detached tensor storage, retention of planted strings, different packed weights after changed text, once-only token prefill, deterministic repeat queries, fixed threshold decisions and serialization identity roundtrips. Different weights after a logic flip show sensitivity; they do not show a correct generated explanation of the flip.', '',
    'Intrinsic salience tests often construct predictive distributions deliberately, or wrap a mini-model with synthetic logits that identify the planted ID/negation region. This isolates mathematical signal behavior but is not an independent pretrained-model multilingual benchmark.', '',
    'The generative suite tests check finite logits, cache shapes, replay lengths, deterministic decoding, JSON output and plumbing. They do not require the random mini-model to answer natural-language questions correctly. Thus 34 passing tests and 0% task accuracy in a dry run are compatible.', '',
    'Rust source includes three tests for loaded Bloom behavior/saturation, window-integral selection and flanking noise. Cargo was not available locally. No Rust/Python binding exists in this checkout, so those helpers do not accelerate the executed Python paths.', '',
    'See [raw pytest log](../benchmark-results/logs/pytest.log), [JUnit XML](../benchmark-results/pytest.xml), and [process measurement](../benchmark-results/pytest-process.json).']
write('source-code-analysis/tests.md','\n'.join(testlines))

cfgsrc=(UP/'hybrid_cls_v2/config.py').read_text()
cfgtree=ast.parse(cfgsrc)
cl=next(x for x in cfgtree.body if isinstance(x,ast.ClassDef))
fields=['# Configuration reference','','Defaults are extracted from the pinned dataclass. See the authored source walkthrough for behavioral caveats. `isolation_hmac_key` default is intentionally summarized as deployment configuration, not duplicated here.','','| Field | Default expression |','|---|---|']
for x in cl.body:
    if isinstance(x,ast.AnnAssign) and isinstance(x.target,ast.Name) and x.value:
        value=ast.unparse(x.value) if x.target.id!='isolation_hmac_key' else 'Built-in default; configure through deployment secret management'
        fields.append(f'| `{x.target.id}` | `{value}` |')
fields+=['','`neocortex_budget_bytes`, `hippocampus_budget_bytes`, and `spill_boundary_bytes` are computed properties. Trust/habituation override attributes used by `getattr` in neocortex.py are not accepted as constructor keyword arguments. Not every field is equally active in every execution path; inspect its uses before tuning.']
write('source-code-analysis/configuration.md','\n'.join(fields))

write('diagrams/README.md', '''
# Diagrams

These are independently authored explanatory diagrams. They separate working memory, packed state, materialization and fallback instead of repeating a single cold-byte headline. Mermaid source files are included for editing.

## Compression and serving

```mermaid
flowchart TD
    A[Authoritative source and token IDs] --> R[Chunk routing: probabilities, empirical rate, noise gate]
    R --> P[Temporary O L profile and candidate spans]
    P --> N[Gated online LoRA adaptation]
    P --> H[Selected exact token spans and recency tail]
    H --> S[Tracked evictions: Bloom and overflow stats]
    N --> C[Cold register: packed adapters plus tokens plus spill]
    H --> C
    S --> C
    C --> M[Activate: unpack floating adapters and prefill bounded excerpts]
    M --> W[Warm session: adapters and episodic KV or recurrent cache]
    Q[Query tokens and optional symbols] --> D[Spill policy]
    C --> D
    W --> F[Copy or dequantize cache; adapted model forward]
    Q --> F
    F --> L[Compressed logits and spill decision]
    D --> L
    L --> B{Caller honors escalation?}
    B -->|within policy| O[Decode or return logits]
    B -->|spill| X[Full-context processing or external retrieval]
    A --> X
```

## Memory lifetimes

```mermaid
flowchart LR
    I[Source plus tokens plus offsets: scales with L] --> P[Prefill profile: scales with L]
    P --> T[Chunk workspace and optimizer: model/rank/chunk dependent]
    T --> C[Cold payload: at most B tensor bytes]
    C --> W[Warm: cold plus float adapters plus excerpt cache]
    W --> Q[Query peak: warm plus cache copy plus activations]
    Q --> G[Generation: additional query/output cache]
    I --> E[Exact fallback still needs source]
```

## Request sequence

```mermaid
sequenceDiagram
    participant App
    participant Engine
    participant Router
    participant Adapter
    participant Store
    participant Model
    App->>Engine: prefill(ids, text, offsets)
    Engine->>Router: route
    Router->>Model: local chunk forwards, no past KV
    Router-->>Engine: ephemeral profile
    Engine->>Adapter: gated TTT and INT8 pack
    Adapter->>Model: temporary hooks and chunk gradients
    Engine->>Store: select spans and track evictions
    Engine-->>App: cold register
    App->>Engine: materialize_session
    Engine->>Model: adapted bounded-token forward once
    Engine-->>App: warm session
    loop queries
        App->>Engine: query(session, query_ids, symbols)
        Engine->>Store: evaluate spill and prepare cache copy
        Engine->>Model: adapted query forward
        Engine-->>App: logits plus spill flag
        opt spill requires full source
            App->>Model: application-managed exact context or retrieval
        end
    end
```

The [interactive demo](../interactive-demo/index.html) lets you vary the analytical KV baseline and inspect actual local cold/warm measurements. Its architecture buttons are explanatory; they do not execute a language model.
''')

# Keep editable Mermaid source alongside Markdown views.
diagram_text=(ROOT/'diagrams/README.md').read_text()
for name, block in zip(['architecture','memory-lifetimes','request-sequence'],re.findall(r'```mermaid\n(.*?)```',diagram_text,re.S)):
    write(f'diagrams/{name}.mmd',block)

primary = [
('Transformer','Attention Is All You Need','https://arxiv.org/abs/1706.03762','Foundational architecture; shape/complexity teaching is independently derived.'),
('LoRA','LoRA: Low-Rank Adaptation of Large Language Models','https://arxiv.org/abs/2106.09685','Low-rank adaptation precedent.'),
('TTT','Learning to (Learn at Test Time): RNNs with Expressive Hidden States','https://arxiv.org/abs/2407.04620','Related learned updateable-state architecture, not identical to this implementation.'),
('Fast weights','Linear Transformers Are Secretly Fast Weight Programmers','https://arxiv.org/abs/2102.11174','Precedent connecting finite fast weights and attention.'),
('CLS','Why there are complementary learning systems in the hippocampus and neocortex','https://pubmed.ncbi.nlm.nih.gov/7624455/','Biological inspiration; not proof of this engineering design.'),
('Bloom','Space/Time Trade-offs in Hash Coding with Allowable Errors','https://pages.cs.wisc.edu/~markhill/restricted/cacm70_bloom.pdf','Original membership space/error tradeoff.'),
('GQA','GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints','https://arxiv.org/abs/2305.13245','Native cache-head sharing.'),
('MLA','DeepSeek-V2','https://arxiv.org/abs/2405.04434','Native latent attention architecture.'),
('PagedAttention','Efficient Memory Management for Large Language Model Serving with PagedAttention','https://arxiv.org/abs/2309.06180','Serving allocation/sharing, not constant-memory semantic compression.'),
('FlashAttention','FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness','https://arxiv.org/abs/2205.14135','Exact attention kernel/IO optimization.'),
('KIVI','KIVI: A Tuning-Free Asymmetric 2bit Quantization for KV Cache','https://arxiv.org/abs/2402.02750','KV precision reduction baseline.'),
('StreamingLLM','Efficient Streaming Language Models with Attention Sinks','https://arxiv.org/abs/2309.17453','Bounded-window baseline.'),
('H2O','Heavy-Hitter Oracle for Efficient Generative Inference','https://arxiv.org/abs/2306.14048','Attention-based cache selection.'),
('SnapKV','SnapKV: LLM Knows What You are Looking for Before Generation','https://arxiv.org/abs/2404.14469','Prompt-observation cache selection.'),
('RAG','Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks','https://arxiv.org/abs/2005.11401','External source/index alternative.'),
('RULER','RULER: What\'s the Real Context Size of Your Long-Context Language Models?','https://arxiv.org/abs/2404.06654','Evaluation scope: official benchmark broader than these synthetic four-probe subsets.'),
('Mamba','Mamba: Linear-Time Sequence Modeling with Selective State Spaces','https://arxiv.org/abs/2312.00752','Alternative pretrained state-space architecture.'),
('Gated DeltaNet','Gated Delta Networks: Improving Mamba2 with Delta Rule','https://arxiv.org/abs/2412.06464','Related real recurrent architecture; CPU scaffold is simplified.'),
]
write('sources/README.md','\n'.join(['# Evidence and source register','','External primary pages were opened/searched during the investigation on 2026-12-25. The papers support conceptual mechanism comparisons, not measured superiority of this project. Full external papers were not reproduced. Repository-specific claims use pinned source links and local receipts.','','| Topic | Primary source | Use |','|---|---|---|']+[f'| {topic} | [{title}]({url}) | {use} |' for topic,title,url,use in primary]+['',f'Upstream repository: [pinned tree]({BASE.replace("/blob/","/tree/")[:-1]}). Exact commit and file hashes are in `upstream-commit.txt` and `upstream-inventory.json`. `symbol-index.json` is mechanically extracted source metadata; `inspection-coverage.json` records artifact checks. `author-reported/` contains verbatim copies of the three upstream result JSON files with original checksums in the inventory and the upstream license text.', '', 'The model revision page could not be accessed through the web tool. No claim of independent model provenance, GPU benchmark authentication, patent novelty, or exhaustive literature coverage is made. Original toy-study training/data/raw-record artifacts referenced by prose are absent from this checkout. Duplicate PDFs were parsed; source Markdown/TeX takes precedence where PDF mathematical glyph extraction is ambiguous.']))
write('sources/external-sources.json',json.dumps([{'topic':t,'title':title,'url':url,'use':use,'checked_date':'2026-12-25'} for t,title,url,use in primary],indent=2))

print('Built complete file map, 361-symbol atlas, test/config indexes, diagrams and sources.')
