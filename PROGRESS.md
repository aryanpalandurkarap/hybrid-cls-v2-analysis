# Investigation progress

Upstream: https://github.com/Symbolia-Assurance/hybrid-cls-v2

Pinned commit: `a04ce55df8183e02a0ca57994172657daa39e045`

- [x] Clone upstream separately and record commit.
- [x] Inventory and inspect all tracked material: 58 files, 19 Python files, 361 symbols, SVG/PNG inventory, two matching 18-page PDFs.
- [x] Explain prerequisites with analogies, equations, diagrams, and runnable exercises.
- [x] Trace architecture and source symbols with pinned line references, plus a captured 41-token worked example.
- [x] Derive cold/warm/peak memory, compute, salience, norm, capacity and amortization formulas.
- [x] Inspect execution paths and dependencies before running.
- [x] Create isolated CPU environment; capture actual versions and hardware.
- [x] Run all 34 Python tests, quickstart, structural 4k–128k, legacy parity, and modern five-suite CPU benchmarks with raw logs/time/RSS.
- [x] Run independent memory, cache, replacement, quantization, norm, selector/merge boundary and chunk-consistency checks.
- [x] Build and verify offline interactive demonstration with desktop/mobile browser checks and screenshots.
- [x] Audit major author claims against source, local evidence and all three author JSON receipts.
- [x] Compare related approaches using primary sources; no new competitive model benchmark claimed.
- [x] Document production limitations, reproduced correctness gaps, defensive engineering and conditional application fit.
- [x] Validate local links, pinned source lines, artifact formats, upstream checksums and clean tracked status; final verification receipt included.

## Explicitly not reproduced

- 35B/L40S GPU measurements: host has 4 GiB VRAM and CPU PyTorch; author numbers remain labeled author-reported.
- Rust tests and independent paper typesetting: Cargo/Rust/TeX/BibTeX absent; source tests and compiled paper artifacts inspected.
- Original trained 10.72M Pareto study, raw corpus/split assets and pretrained 0.5B six-domain experiment: original artifacts/pipeline absent from checkout.
- Fused CUDA Docker acceleration, many-session throughput, laptop trained-model deployment and competitor head-to-head runs: not executed.
- External checkpoint revision provenance: model page inaccessible through web tool; no weights fetched.

These omissions are documented in [experiment setup notes](experiments/setup-and-failures.md) and [results](benchmark-results/README.md). The feasible investigation phases are complete; blocked reproductions are not counted as successful experiments.

## Phase outcomes

1. Repository map and provenance completed without upstream tracked edits.
2. Fundamentals and mathematical teaching completed with explicit unit/complexity caveats.
3. Architecture and source walkthrough completed, including what each component's removal changes.
4. CPU structural behavior reproduced, with all upstream Python tests passing.
5. Quality claims limited: random-model generation scored 0% for both baselines.
6. Two controlled unflagged text-loss cases and stale/replacement semantics independently reproduced.
7. Knowledge repository, standalone demo, exported plots, raw evidence, reproducibility scripts and final validation delivered.
