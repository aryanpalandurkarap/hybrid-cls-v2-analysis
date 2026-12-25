# Architecture: what is stored, learned, and returned

The implementation is a bounded **document-conditioned serving state**, not a lossless replacement for every original KV entry. It performs local context analysis and adaptation, keeps selected raw tokens, and rebuilds their KV under the adapted model. Query results are logits plus a policy flag; the core engine does not generate a full answer or retrieve original source on its own.

## Three memory lifetimes

| Lifetime | Contents | Bound with respect to original length L |
|---|---|---|
| Prefill input and working state | Complete token tensor, optional text/offsets, O(L) routing arrays, candidate lists, chunk logits, gradients and optimizer tensors | O(L) input/profile memory plus model and chunk/adapter workspaces |
| Cold register | Packed INT8 A/B factors and scales, bounded episodic token buffer, valid length, Bloom/stats, configuration and metadata | Fixed tensor payload for fixed model/config; serialization and object overhead add bytes |
| Warm session | Cold register plus floating adapters plus materialized episodic KV/recurrent state | Bounded independently of L, but exceeds the cold-register budget and depends on model dimensions/token cap |

The model itself exists throughout. Query working state adds unpacked or cloned cache tensors, activations, logits, and possibly a growing generated-token cache. Host-side original source may be needed for escalation. `measure_physical_tensor_bytes` counts reachable tensor storages, not process RSS or every Python byte. [hybrid_cls_v2/engine.py:55](https://github.com/Symbolia-Assurance/hybrid-cls-v2/blob/a04ce55df8183e02a0ca57994172657daa39e045/hybrid_cls_v2/engine.py#L55)

The authors' own generative Suite D receipt reports **93,878,000 session-cache bytes**, in addition to the 28,515,492-byte cold register. For its 130 targets, the neocortex payload implies 28,508,160 adapter elements after subtracting two float32 scales per target; the source's BF16 CUDA unpack adds about 57,016,320 bytes. Combining cold state, those adapters, and reported cache gives approximately 179,409,812 bytes (171.10 MiB) before query copies/model/workspace. This is a source-derived accounting illustration from an author-reported receipt, not a new GPU measurement, and cold CPU tensors versus GPU tensors must be budgeted on their respective devices.

## Input → register

`CLSV2Engine.prefill(model, token_ids, source_text, site_table, repo_id, offset_mapping)` validates a single-sequence shape and optionally enforces FP32 MoE router weights. It calls three cooperating components:

1. **AmbientSurprisalRouter.route:** read chunks with overlap, compute next-token probabilities, collect temporary surprisal/entropy, estimate empirical compressibility, gate sustained noise, build intrinsic/plugin candidate spans and a pooled hidden summary.
2. **NeocortexFastWeights.prefill:** choose rank and projections that fit the adapter allocation, initialize or warm-start low-rank factors, run chunked gated TTT with habituation and norm bounds, then pack to INT8.
3. **HippocampusEpisodicStore.select_and_pack:** allocate a fixed token buffer; keep all non-noise tokens if they fit, otherwise reserve a tail and greedily retain candidate spans. Track some evicted symbols in the spill filter.

The engine packages the two stores with repo identity metadata, scalar telemetry, and an authentication tag, then enforces tensor-payload budget checks. [hybrid_cls_v2/engine.py:344](https://github.com/Symbolia-Assurance/hybrid-cls-v2/blob/a04ce55df8183e02a0ca57994172657daa39e045/hybrid_cls_v2/engine.py#L344)

## Register → active session

`materialize_session()` unpacks A/B factors into floating tensors once. With those adapters temporarily installed, it runs a forward pass on the bounded episodic token sequence. Tuple K/V caches are quantized; arbitrary structured cache objects are copied in their native form. The session records token count, materialization time, and prefill-call count. [hybrid_cls_v2/engine.py:563](https://github.com/Symbolia-Assurance/hybrid-cls-v2/blob/a04ce55df8183e02a0ca57994172657daa39e045/hybrid_cls_v2/engine.py#L563) [hybrid_cls_v2/hippocampus.py:199](https://github.com/Symbolia-Assurance/hybrid-cls-v2/blob/a04ce55df8183e02a0ca57994172657daa39e045/hybrid_cls_v2/hippocampus.py#L199)

The word *once* refers to computing the episodic tokens' model states. Each subsequent query still dequantizes tuple caches or deep-clones structured caches. This avoids token replay but does not eliminate per-query preparation or allocation.

## Session → logits

`query()` evaluates spill status from the register and optional caller-supplied symbols. It materializes a fresh query-specific past state, sets position offset to the compact episodic length, applies the session adapters with hooks, and forwards only query tokens. The returned `CLSV2QueryResult` contains logits, spill decision, timing, cache-use indicator, token count, hit index, and repo ID. [hybrid_cls_v2/engine.py:617](https://github.com/Symbolia-Assurance/hybrid-cls-v2/blob/a04ce55df8183e02a0ca57994172657daa39e045/hybrid_cls_v2/engine.py#L617)

Even if spill is set, core `query()` still computes compressed logits. The caller must honor `should_escalate_to_ol`. The separate serving router can recompute on complete context after a flagged result. That path needs original `context_ids` supplied with the request. It is not a built-in persistent source retrieval service.

## Incremental update

`update_diff()` analyzes only the supplied diff tokens, warm-starts packed factors with decay, and merges newly packed spans into old episodic tokens. It recomputes register metadata/tags and checks byte limits. Cost is independent of the historical original length when budget/model are fixed, but includes O(B) unpack/repack/merge work. The input is text to learn, not a unified diff parser. Deletion, rename, version provenance, and contradiction resolution are application responsibilities. [hybrid_cls_v2/engine.py:445](https://github.com/Symbolia-Assurance/hybrid-cls-v2/blob/a04ce55df8183e02a0ca57994172657daa39e045/hybrid_cls_v2/engine.py#L445) [hybrid_cls_v2/hippocampus.py:484](https://github.com/Symbolia-Assurance/hybrid-cls-v2/blob/a04ce55df8183e02a0ca57994172657daa39e045/hybrid_cls_v2/hippocampus.py#L484)

## Serving policy

`HybridServingRouter` uses fixed length/reuse thresholds (8192 tokens or two expected queries by default) and an LRU of at most 64 sessions. These are heuristics, not measured online cost estimates. Cache identity is the caller-provided string, with no context/model/tokenizer revision validation on a cache hit. A miss pre-fills and materializes. A spill result invokes `_run_standard_kv`, which concatenates context and query and runs a full forward with `use_cache=False`; this is not a native paged-serving KV scheduler. [hybrid_cls_v2/serving_router.py:163](https://github.com/Symbolia-Assurance/hybrid-cls-v2/blob/a04ce55df8183e02a0ca57994172657daa39e045/hybrid_cls_v2/serving_router.py#L163) [hybrid_cls_v2/serving_router.py:219](https://github.com/Symbolia-Assurance/hybrid-cls-v2/blob/a04ce55df8183e02a0ca57994172657daa39e045/hybrid_cls_v2/serving_router.py#L219)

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
