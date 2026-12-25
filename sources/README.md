# Evidence and source register

External primary pages were opened/searched during the investigation on 2026-12-25. The papers support conceptual mechanism comparisons, not measured superiority of this project. Full external papers were not reproduced. Repository-specific claims use pinned source links and local receipts.

| Topic | Primary source | Use |
|---|---|---|
| Transformer | [Attention Is All You Need](https://arxiv.org/abs/1706.03762) | Foundational architecture; shape/complexity teaching is independently derived. |
| LoRA | [LoRA: Low-Rank Adaptation of Large Language Models](https://arxiv.org/abs/2106.09685) | Low-rank adaptation precedent. |
| TTT | [Learning to (Learn at Test Time): RNNs with Expressive Hidden States](https://arxiv.org/abs/2407.04620) | Related learned updateable-state architecture, not identical to this implementation. |
| Fast weights | [Linear Transformers Are Secretly Fast Weight Programmers](https://arxiv.org/abs/2102.11174) | Precedent connecting finite fast weights and attention. |
| CLS | [Why there are complementary learning systems in the hippocampus and neocortex](https://pubmed.ncbi.nlm.nih.gov/7624455/) | Biological inspiration; not proof of this engineering design. |
| Bloom | [Space/Time Trade-offs in Hash Coding with Allowable Errors](https://pages.cs.wisc.edu/~markhill/restricted/cacm70_bloom.pdf) | Original membership space/error tradeoff. |
| GQA | [GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints](https://arxiv.org/abs/2305.13245) | Native cache-head sharing. |
| MLA | [DeepSeek-V2](https://arxiv.org/abs/2405.04434) | Native latent attention architecture. |
| PagedAttention | [Efficient Memory Management for Large Language Model Serving with PagedAttention](https://arxiv.org/abs/2309.06180) | Serving allocation/sharing, not constant-memory semantic compression. |
| FlashAttention | [FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness](https://arxiv.org/abs/2205.14135) | Exact attention kernel/IO optimization. |
| KIVI | [KIVI: A Tuning-Free Asymmetric 2bit Quantization for KV Cache](https://arxiv.org/abs/2402.02750) | KV precision reduction baseline. |
| StreamingLLM | [Efficient Streaming Language Models with Attention Sinks](https://arxiv.org/abs/2309.17453) | Bounded-window baseline. |
| H2O | [Heavy-Hitter Oracle for Efficient Generative Inference](https://arxiv.org/abs/2306.14048) | Attention-based cache selection. |
| SnapKV | [SnapKV: LLM Knows What You are Looking for Before Generation](https://arxiv.org/abs/2404.14469) | Prompt-observation cache selection. |
| RAG | [Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks](https://arxiv.org/abs/2005.11401) | External source/index alternative. |
| RULER | [RULER: What's the Real Context Size of Your Long-Context Language Models?](https://arxiv.org/abs/2404.06654) | Evaluation scope: official benchmark broader than these synthetic four-probe subsets. |
| Mamba | [Mamba: Linear-Time Sequence Modeling with Selective State Spaces](https://arxiv.org/abs/2312.00752) | Alternative pretrained state-space architecture. |
| Gated DeltaNet | [Gated Delta Networks: Improving Mamba2 with Delta Rule](https://arxiv.org/abs/2412.06464) | Related real recurrent architecture; CPU scaffold is simplified. |

Upstream repository: [pinned tree](https://github.com/Symbolia-Assurance/hybrid-cls-v2/tree/a04ce55df8183e02a0ca57994172657daa39e045). Exact commit and file hashes are in `upstream-commit.txt` and `upstream-inventory.json`. `symbol-index.json` is mechanically extracted source metadata; `inspection-coverage.json` records artifact checks. `author-reported/` contains verbatim copies of the three upstream result JSON files with original checksums in the inventory and the upstream license text.

The model revision page could not be accessed through the web tool. No claim of independent model provenance, GPU benchmark authentication, patent novelty, or exhaustive literature coverage is made. Original toy-study training/data/raw-record artifacts referenced by prose are absent from this checkout. Duplicate PDFs were parsed; source Markdown/TeX takes precedence where PDF mathematical glyph extraction is ambiguous.
