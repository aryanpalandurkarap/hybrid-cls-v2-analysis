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
