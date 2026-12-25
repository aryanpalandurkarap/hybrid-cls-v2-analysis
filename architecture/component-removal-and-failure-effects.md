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
