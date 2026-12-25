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
