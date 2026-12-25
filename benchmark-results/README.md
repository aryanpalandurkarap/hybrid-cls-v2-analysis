# Independently executed results

The tables are generated from captured receipts, not copied from upstream claims. All model experiments here used CPU synthetic/randomly initialized mini-models. None establishes trained 35B language quality. See the [claim audit](../limitations/claims-and-benchmark-audit.md) for author-reported results and benchmark semantics.

## Execution receipts

| Entry point | Exit | Wall seconds | Sampled peak tree RSS MiB | Raw output |
|---|---:|---:|---:|---|
| pytest | 0 | 114.682 | 477.4 | [log](logs/pytest.log) |
| quickstart | 0 | 7.152 | 378.0 | [log](logs/quickstart.log) |
| structural | 0 | 28.884 | 403.3 | [log](logs/structural.log) |
| parity | 0 | 25.455 | 1006.5 | [log](logs/parity.log) |
| generative | 0 | 21.555 | 389.7 | [log](logs/generative.log) |
| independent | 0 | 7.379 | 319.4 | [log](logs/independent.log) |
| edge-checks | 0 | 3.174 | 225.8 | [log](logs/edge-checks.log) |
| demo-verification | 0 | 3.396 | 682.6 | [log](logs/demo-verification.log) |
| artifact-inspection | 0 | 1.845 | 73.3 | [log](logs/artifact-inspection.log) |
| author-figure-generation | 0 | 0.366 | 29.6 | [log](logs/author-figure-generation.log) |
| plot-results | 0 | 2.610 | 95.8 | [log](logs/plot-results.log) |
| worked-trace | 0 | 5.233 | 292.8 | [log](logs/worked-trace.log) |
| author-receipt-audit | 0 | 0.169 | 16.2 | [log](logs/author-receipt-audit.log) |
| configuration-roundtrip | 0 | 3.796 | 212.1 | [log](logs/configuration-roundtrip.log) |

RSS is sampled every 50 ms for each subprocess plus descendants; this can miss short peaks. It includes runtime/model/allocator/workspace overhead and is neither the cold tensor budget nor CUDA memory. Browser-process measurements include Chrome descendants. Wall seconds include Python startup and process overhead. Pytest itself reports 34 passed in 112.80 s; the outer process takes longer. No threshold claim should use one noisy host run as a performance guarantee.

## Structural 4k → 128k sweep

| Tokens | Cold tensor B | Hippocampus B | Prefill ms | Activate ms | Query p50 ms | Marker recall (logic / UUID) |
|---:|---:|---:|---:|---:|---:|---|
| 4,096 | 65,276 | 1,684 | 2581.533 | 38.858 | 6.629 | 100% / 100% |
| 16,384 | 65,276 | 1,684 | 1375.641 | 46.231 | 7.365 | 100% / 100% |
| 65,536 | 65,276 | 1,684 | 3119.225 | 44.763 | 6.565 | 100% / 100% |
| 131,072 | 65,276 | 1,684 | 5248.047 | 42.159 | 7.052 | 100% / 100% |

All six gates passed: `True`. This source-derived gate checks retained markers and deterministic source-based verdicts, not generated-answer correctness. Every session prefills its episodic tokens once; query preparation can still allocate/dequantize cache. The 4k prefill includes cold framework/optimizer warmup. The standard FP8/BF16 cache columns in upstream structural JSON are analytical projections over full-attention layers, not allocated/measured cache tensors; recurrent state and scale overhead are excluded. `compression_vs_35b_*` fields divide by the nominal budget, while `compression_vs_model_fp8` divides by actual cold payload, so denominators differ.

## Older parity evaluator

At 4,096 context tokens and 6 probes, reported first-token agreement was 0.0%, token-position agreement 2.08%, and mean next-token KL 0.299032 nats. These outputs come from a random model. The script's `multi_token_exact_agreement` name overstates its token-position metric.

Reported full/CLS p50s were 3070.834 / 57.058 ms. The full side re-forwards the complete prefix at every step; it is not resident KV serving and the timing difference must not be advertised as a fair cache speedup. Diff update took 41.884 ms for 228 tokens, with base/diff UUID and guard retention true. Its 64.7× field compares against full CLS prefill on this input, including cold overhead.

## Modern five-suite dry run

All five suites executed. Retrieval, code, documents, intrinsic short answers and their full-context baselines scored 0% task accuracy with this untrained model. The pipeline's successful exit and JSON schema are plumbing checks. Intrinsic CLS/full agreement was 100% despite both being wrong, illustrating that parity alone is not task accuracy.

Warm short-generation query p50 was 85.419 ms for CLS and 73.591 ms for resident full KV (speed ratio 0.862). Materialization was 40.935 ms, update_diff 41.248 ms, and reported post-warmup prefill throughput 9976.67 tok/s. This is a tiny CPU scaffold, not a GPU throughput prediction.

## Independent cold/warm/full-cache accounting

| Original tokens | Cold B | Serialized B | Float adapters B | Packed excerpt cache B | Warm total tensor B | Full resident cache B | Full cache / warm |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 512 | 32,124 | 33,764 | 126,976 | 5,408 | 164,508 | 71,680 | 0.44× |
| 2,048 | 32,124 | 33,769 | 126,976 | 5,632 | 164,732 | 268,288 | 1.63× |
| 8,192 | 32,124 | 33,773 | 126,976 | 5,408 | 164,508 | 1,054,720 | 6.41× |

The cold tensor count is fixed; serialization adds headers/metadata and varies slightly. CPU floating adapters add 126,976 bytes. At 512 tokens, the warm CLS session is larger than the full cache. At 8192, it is smaller by roughly 6.4×, before query-copy/activation differences. The base model is shared and omitted from both cache columns. First independent prefill includes initialization warmup; timings are descriptive, not a fitted scaling law.

## Independent correctness observations

| Check | Observed result |
|---|---|
| Exact selection boundary | Accepted 48-token critical span plus 16-token tail gains a separator; first token is clipped and spill remains WITHIN_CAPACITY |
| Incremental critical merge | New critical text kept; old trailing marker dropped without spill in controlled profile |
| Session identity | Reusing caller key returns old session despite changed input source |
| Replacement update | Both old and new predicates remain in compacted tokens |
| Intrinsic engine path | One empirical UUID/hex regex finditer call with intrinsic salience selected |
| FP8 label | Packed tensor dtype is torch.int8 |
| Gram norm | Dense and Gram-trace calculations differ by about 2.35e-7 |
| KV quantization | INT4/INT8 reconstruction errors stay below the tested half-scale bound |

The norm/quantization checks pass their mathematical assertions. The boundary/merge/cache observations are intentionally reproduced limitations; successful execution of their assertions is not a claim of upstream correctness.

## Chunk semantics check

For the hybrid mini-model, changing prefill chunk length from a single 512-token forward to 64-token chunks changes query logits by a maximum 0.071359; 256-token chunks differ by 0.018453. Its averaged recurrent carry is chunk-sensitive. An all-GQA two-layer configuration agrees within 1e-5, with maximum difference 3.58e-07 for 64-token chunks. This validates conventional-cache mechanics while limiting what can be inferred from the hybrid scaffold.

## Not executed / not independently verified

- Cargo/Rust tests: tools absent on PATH; no global toolchain installed. Three source tests were inspected.
- GPU 35B / L40S reproduction: local RTX 3050 has 4 GiB VRAM and the environment has CPU PyTorch; author hardware/model run not reproduced.
- Exact external model revision provenance: web access to the specified model revision failed; no weight download attempted.
- Original trained 10.72M Pareto/corpus study and real pretrained 0.5B six-domain ablation: original weights/corpora/raw study pipeline absent; tables and controlled synthetic tests are not substitutes.
- Docker fused-kernel build and projected acceleration: not run on this Windows CPU investigation.
- Independent paper typesetting: TeX/BibTeX unavailable. Both 18-page PDF copies parsed and matched; LaTeX environment/citation structure checked.
- External competitors: mechanism comparison only; no new head-to-head model benchmark.

## Failure accounting

The complete upstream CPU runs exited 0. Initial infrastructure/setup failures are documented in [setup-and-failures](../experiments/setup-and-failures.md). One initial independent edge-check run had a mistake in our fixture length assertion; its log/process receipt is preserved with the `initial-fixture-error` suffix, the fixture was corrected, and the focused check reran successfully. This was not an upstream failure.
