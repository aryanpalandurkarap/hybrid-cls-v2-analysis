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

## Exported local measurement figure

![Independent CPU memory and latency](measured-cpu-memory-and-latency.png)

[SVG export](measured-cpu-memory-and-latency.svg) · [Source data CSV](../benchmark-results/independent-memory.csv) · [Plot script](../experiments/plot_results.py). The two panels use different stated mini-model configurations and must not be pooled as one performance series.
