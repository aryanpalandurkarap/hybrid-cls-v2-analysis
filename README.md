# Hybrid CLS-v2: an independent technical knowledge repository

**Finding:** Hybrid CLS-v2 implements a bounded, document-conditioned memory using online LoRA and selected source excerpts. Its cold tensor payload is demonstrably fixed on CPU tests. That is a useful engineering property, but it is not a guarantee of full-context answer equivalence, total serving memory within the same budget, or universally sound overflow detection. Independent checks reproduced critical-text loss without spill at two boundaries.

Upstream: [Symbolia-Assurance/hybrid-cls-v2](https://github.com/Symbolia-Assurance/hybrid-cls-v2)  
Pinned commit: `a04ce55df8183e02a0ca57994172657daa39e045`  
Investigation date: 2026-12-25  
Original checkout: sibling `hybrid-cls-v2-upstream`, tracked files unchanged. This directory is a separate local Git repository; no upstream publication or modification is included.

## Begin here

| Reader | Suggested route |
|---|---|
| Beginner | [Attention and KV cache](fundamentals/01-transformers-attention-and-cache.md) → [LoRA and TTT](fundamentals/02-lora-fast-weights-and-test-time-training.md) → [Quantization, CLS and Bloom](fundamentals/03-quantization-cls-bloom-and-compression.md) → [architecture](architecture/README.md) → [offline interactive demo](interactive-demo/index.html) |
| Software engineer | [Complete file map](repository-breakdown/README.md) → [source walkthrough](source-code-analysis/README.md) → [361-symbol atlas](source-code-analysis/symbol-atlas.md) → [reproduction instructions](experiments/README.md) → [measured results](benchmark-results/README.md) |
| ML researcher / architect | [Mathematical analysis](mathematical-analysis/README.md) → [claim and benchmark audit](limitations/claims-and-benchmark-audit.md) → [production/correctness findings](limitations/production-and-security.md) → [alternative approaches](competitor-analysis/README.md) |

## What was actually reproduced

- All **34 upstream Python tests passed**. The quickstart and all three CPU benchmark entry points completed, including a 4k→128k structural sweep and the five-suite generative dry run.
- The structural sweep retained exactly **65,276 cold tensor bytes** across 4096, 16,384, 65,536 and 131,072 tokens, with 100% planted-marker recall and all six structural gates passing on the random mini-model.
- The random-model generative dry run had **0% task accuracy for both full and compressed baselines**. It validates interfaces and execution, not pretrained-model quality. The older parity evaluator showed 0% first-token agreement and has an unfair full-recompute latency baseline.
- A separate small-model memory experiment measured **32,124 cold bytes** versus about **164,500 warm-session tensor bytes**, plus query copies and model/activation memory. Warm-state savings depend on context length and model configuration.
- Independent checks reproduced selector separator clipping, incremental loss of an old anchor without spill, stale same-key session reuse, coexistence of replaced predicates, an empirical regex call in the intrinsic engine path, and INT8 packing under the FP8 label.
- The standalone demo passed desktop/mobile browser interaction, formula, data-consistency and offline checks. Raw logs, environment/lock snapshots, JSON outputs, JUnit XML, artifact inventory, checksums and screenshots are included.

The **35B/L40S results remain author-reported**. This machine has a 4 GiB GPU and used CPU PyTorch. Rust and TeX tools were absent. Original toy-model training/data/raw study artifacts were not available. These are explicit limits, not successful reproductions.

## How the system works in one paragraph

The router reads local chunks and estimates which tokens look predictable, important, or noisy. A small set of LoRA matrices learns from non-noise chunks. A bounded token buffer keeps chosen verbatim excerpts and a recent tail. Some evictions are recorded in a Bloom filter and score accumulator. The cold register packs adapters plus tokens. Activating it expands adapters and computes the excerpts' KV/recurrent cache once. Queries reuse copies of that cache under the adapters; the core returns logits and a spill flag. An application must obtain full source and process it separately when escalation is required.

## Contents

| Directory | Responsibility |
|---|---|
| [fundamentals/](fundamentals/01-transformers-attention-and-cache.md) | Analogies, dimensions, equations, small executable exercises |
| [repository-breakdown/](repository-breakdown/README.md) | All 58 tracked upstream files, dependencies, execution review |
| [architecture/](architecture/README.md) | Dataflow, memory lifetimes, component contracts and removal effects |
| [source-code-analysis/](source-code-analysis/README.md) | Important classes/methods, pinned lines, every Python symbol, test/config indexes |
| [mathematical-analysis/](mathematical-analysis/README.md) | Payload/warm/peak bounds, compute, salience, norm derivation, capacity and amortization |
| [experiments/](experiments/README.md) | Inspected runnable scripts, locks, measurement methodology and failure accounting |
| [benchmark-results/](benchmark-results/README.md) | Actual local JSON/logs/process memory/time and JUnit output |
| [competitor-analysis/](competitor-analysis/README.md) | Primary-source mechanism comparison and fair future benchmark design |
| [limitations/](limitations/claims-and-benchmark-audit.md) | Claim ledger, reproducible counterexamples, correctness and serving risks |
| [business-use-cases/](business-use-cases/README.md) | Conditional product fit, adoption requirements and measurable economics |
| [diagrams/](diagrams/README.md) | Editable Mermaid views, browser screenshots and measured figures |
| [interactive-demo/](interactive-demo/README.md) | Self-contained offline memory/architecture laboratory |
| [sources/](sources/README.md) | Pinned provenance, inventory/checksums, author receipts and verified primary-source links |

## Evidence conventions

**Local** = executed here with raw receipts. **Source-derived** = code inspection or an independently derived equation. **Author-reported** = upstream tables/JSON not rerun on their original hardware. **Unverified** = missing hardware, artifact or access. A nominal budget, analytical projection, measured tensor count, process RSS and CUDA allocated peak are different measures and are labeled accordingly.

The walkthrough and analyses are authored explanations. The file/symbol/config indexes and result tables are generated from captured material. They are useful navigation, not independent endorsements of upstream docstrings. All references target the pinned commit where possible. External papers support mechanisms; no new competitive benchmark or patent/novelty certification is claimed.

## Use and reproduce

Open `interactive-demo/index.html` directly in a browser; it needs no network or model. Follow [experiments/README.md](experiments/README.md) to rebuild the CPU environment and repeat the checks. Read [PROGRESS.md](PROGRESS.md) for phase completion and explicit hardware/tool omissions. Preserve original receipts before rerunning scripts because named outputs are overwritten.

Upstream code, paper, diagrams and result receipts retain their authorship and custom license. Copies of author receipts and license are under `sources/author-reported/`; their numbers are not local measurements. The analysis is intended for learning and engineering evaluation, not a production qualification.
