"""Build human-readable result tables from captured JSON; do not synthesize measurements."""
import json
from pathlib import Path
from build_knowledge_base import write

ROOT=Path(__file__).resolve().parents[1]
RESULTS=ROOT/'benchmark-results'
def read(name):return json.loads((RESULTS/name).read_text())

processes=[read(f'{name}-process.json') for name in ['pytest','quickstart','structural','parity','generative','independent','edge-checks','demo-verification','artifact-inspection','author-figure-generation','plot-results','worked-trace','author-receipt-audit','configuration-roundtrip']]
rows=['# Independently executed results','','The tables are generated from captured receipts, not copied from upstream claims. All model experiments here used CPU synthetic/randomly initialized mini-models. None establishes trained 35B language quality. See the [claim audit](../limitations/claims-and-benchmark-audit.md) for author-reported results and benchmark semantics.','','## Execution receipts','','| Entry point | Exit | Wall seconds | Sampled peak tree RSS MiB | Raw output |','|---|---:|---:|---:|---|']
for p in processes:
    rows.append(f"| {p['name']} | {p['exit_code']} | {p['wall_seconds']:.3f} | {p['sampled_peak_tree_rss_bytes']/2**20:.1f} | [log]({p['log'].replace(chr(92),'/').split('benchmark-results/')[-1]}) |")
rows+=['','RSS is sampled every 50 ms for each subprocess plus descendants; this can miss short peaks. It includes runtime/model/allocator/workspace overhead and is neither the cold tensor budget nor CUDA memory. Browser-process measurements include Chrome descendants. Wall seconds include Python startup and process overhead. Pytest itself reports 34 passed in 112.80 s; the outer process takes longer. No threshold claim should use one noisy host run as a performance guarantee.','','## Structural 4k → 128k sweep','','| Tokens | Cold tensor B | Hippocampus B | Prefill ms | Activate ms | Query p50 ms | Marker recall (logic / UUID) |','|---:|---:|---:|---:|---:|---:|---|']
s=read('structural.json')
for r in s['sweep']:
    rows.append(f"| {r['length_tokens']:,} | {r['cls_v2_register_bytes']:,} | {r['cls_v2_hippocampus_bytes']:,} | {r['prefill_ms']:.3f} | {r['materialize_session_ms']:.3f} | {r['query_p50_ms']:.3f} | {r['logic_flip_recall']:.0%} / {r['buried_uuid_recall']:.0%} |")
rows+=['',f"All six gates passed: `{s['all_gates_passed']}`. This source-derived gate checks retained markers and deterministic source-based verdicts, not generated-answer correctness. Every session prefills its episodic tokens once; query preparation can still allocate/dequantize cache. The 4k prefill includes cold framework/optimizer warmup. The standard FP8/BF16 cache columns in upstream structural JSON are analytical projections over full-attention layers, not allocated/measured cache tensors; recurrent state and scale overhead are excluded. `compression_vs_35b_*` fields divide by the nominal budget, while `compression_vs_model_fp8` divides by actual cold payload, so denominators differ.", '', '## Older parity evaluator', '']
p=read('parity.json')
rows += [f"At {p['context_tokens']:,} context tokens and {p['generative_parity']['num_probes']} probes, reported first-token agreement was {p['generative_parity']['top1_token_agreement']:.1%}, token-position agreement {p['generative_parity']['multi_token_exact_agreement']:.2%}, and mean next-token KL {p['generative_parity']['mean_next_token_kl_nats']:.6f} nats. These outputs come from a random model. The script's `multi_token_exact_agreement` name overstates its token-position metric.", '',f"Reported full/CLS p50s were {p['generative_parity']['full_kv_p50_ms']:.3f} / {p['generative_parity']['cls_v2_p50_ms']:.3f} ms. The full side re-forwards the complete prefix at every step; it is not resident KV serving and the timing difference must not be advertised as a fair cache speedup. Diff update took {p['incremental_diff_update']['diff_update_ms']:.3f} ms for {p['incremental_diff_update']['diff_tokens']} tokens, with base/diff UUID and guard retention true. Its {p['incremental_diff_update']['speedup_vs_full_prefill']}× field compares against full CLS prefill on this input, including cold overhead.", '', '## Modern five-suite dry run', '']
g=read('generative.json')['summary']
t=g['throughput_and_latency']
rows += [f"All five suites executed. Retrieval, code, documents, intrinsic short answers and their full-context baselines scored 0% task accuracy with this untrained model. The pipeline's successful exit and JSON schema are plumbing checks. Intrinsic CLS/full agreement was {g['intrinsic_zero_regex']['cls_vs_full_agreement']:.0%} despite both being wrong, illustrating that parity alone is not task accuracy.", '',f"Warm short-generation query p50 was {t['cls_v2_query_p50_ms']:.3f} ms for CLS and {t['full_kv_query_p50_ms']:.3f} ms for resident full KV (speed ratio {t['query_p50_speedup']:.3f}). Materialization was {t['cls_v2_materialize_ms']:.3f} ms, update_diff {t['cls_v2_update_diff_ms']:.3f} ms, and reported post-warmup prefill throughput {t['cls_v2_prefill_tok_per_s']:.2f} tok/s. This is a tiny CPU scaffold, not a GPU throughput prediction.", '', '## Independent cold/warm/full-cache accounting', '', '| Original tokens | Cold B | Serialized B | Float adapters B | Packed excerpt cache B | Warm total tensor B | Full resident cache B | Full cache / warm |', '|---:|---:|---:|---:|---:|---:|---:|---:|']
ind=read('independent.json')
for r in ind['memory_comparison']:
    rows.append(f"| {r['length_tokens']:,} | {r['register_tensor_bytes']:,} | {r['serialized_bytes']:,} | {r['session_adapter_tensor_bytes']:,} | {r['session_kv_bytes']:,} | {r['session_all_tensor_bytes']:,} | {r['full_resident_cache_tensor_bytes']:,} | {r['full_resident_cache_tensor_bytes']/r['session_all_tensor_bytes']:.2f}× |")
rows += ['', 'The cold tensor count is fixed; serialization adds headers/metadata and varies slightly. CPU floating adapters add 126,976 bytes. At 512 tokens, the warm CLS session is larger than the full cache. At 8192, it is smaller by roughly 6.4×, before query-copy/activation differences. The base model is shared and omitted from both cache columns. First independent prefill includes initialization warmup; timings are descriptive, not a fitted scaling law.', '', '## Independent correctness observations', '', '| Check | Observed result |', '|---|---|', '| Exact selection boundary | Accepted 48-token critical span plus 16-token tail gains a separator; first token is clipped and spill remains WITHIN_CAPACITY |', '| Incremental critical merge | New critical text kept; old trailing marker dropped without spill in controlled profile |', '| Session identity | Reusing caller key returns old session despite changed input source |', '| Replacement update | Both old and new predicates remain in compacted tokens |', '| Intrinsic engine path | One empirical UUID/hex regex finditer call with intrinsic salience selected |', '| FP8 label | Packed tensor dtype is torch.int8 |', '| Gram norm | Dense and Gram-trace calculations differ by about 2.35e-7 |', '| KV quantization | INT4/INT8 reconstruction errors stay below the tested half-scale bound |', '', 'The norm/quantization checks pass their mathematical assertions. The boundary/merge/cache observations are intentionally reproduced limitations; successful execution of their assertions is not a claim of upstream correctness.', '', '## Chunk semantics check', '']
edge=read('edge-checks.json')
rows += [f"For the hybrid mini-model, changing prefill chunk length from a single 512-token forward to 64-token chunks changes query logits by a maximum {edge['hybrid_mini_chunk_consistency']['64']['max_abs_logit_difference']:.6f}; 256-token chunks differ by {edge['hybrid_mini_chunk_consistency']['256']['max_abs_logit_difference']:.6f}. Its averaged recurrent carry is chunk-sensitive. An all-GQA two-layer configuration agrees within 1e-5, with maximum difference {edge['all_gqa_chunk_consistency']['64']['max_abs_logit_difference']:.3g} for 64-token chunks. This validates conventional-cache mechanics while limiting what can be inferred from the hybrid scaffold.", '', '## Not executed / not independently verified', '', '- Cargo/Rust tests: tools absent on PATH; no global toolchain installed. Three source tests were inspected.', '- GPU 35B / L40S reproduction: local RTX 3050 has 4 GiB VRAM and the environment has CPU PyTorch; author hardware/model run not reproduced.', '- Exact external model revision provenance: web access to the specified model revision failed; no weight download attempted.', '- Original trained 10.72M Pareto/corpus study and real pretrained 0.5B six-domain ablation: original weights/corpora/raw study pipeline absent; tables and controlled synthetic tests are not substitutes.', '- Docker fused-kernel build and projected acceleration: not run on this Windows CPU investigation.', '- Independent paper typesetting: TeX/BibTeX unavailable. Both 18-page PDF copies parsed and matched; LaTeX environment/citation structure checked.', '- External competitors: mechanism comparison only; no new head-to-head model benchmark.', '', '## Failure accounting', '', 'The complete upstream CPU runs exited 0. Initial infrastructure/setup failures are documented in [setup-and-failures](../experiments/setup-and-failures.md). One initial independent edge-check run had a mistake in our fixture length assertion; its log/process receipt is preserved with the `initial-fixture-error` suffix, the fixture was corrected, and the focused check reran successfully. This was not an upstream failure.']
write('benchmark-results/README.md','\n'.join(rows))

write('experiments/README.md', r'''
# Reproduce the investigation

## Layout

Keep the repositories as siblings:

```text
workspace/
  hybrid-cls-v2-upstream/    # original checkout, unmodified tracked files
  hybrid-cls-v2-analysis/    # this Git repository
```

Pinned upstream commit: `a04ce55df8183e02a0ca57994172657daa39e045`. The scripts derive sibling paths from their own locations and do not depend on the current working directory. Raw process receipts contain this host's absolute paths, as evidence of the executed commands; they are not secrets or deployment paths.

## Install an isolated CPU environment

The following PowerShell commands are examples for a fresh machine with Python 3.12 and uv installed. Inspect upstream and the local scripts before execution. They can download dependencies, but the dry-run benchmarks do not download models.

```powershell
git clone https://github.com/Symbolia-Assurance/hybrid-cls-v2.git hybrid-cls-v2-upstream
git -C hybrid-cls-v2-upstream checkout a04ce55df8183e02a0ca57994172657daa39e045
python -m venv hybrid-cls-v2-analysis/.venv
uv pip install --python hybrid-cls-v2-analysis/.venv/Scripts/python.exe `
  --index-url https://download.pytorch.org/whl/cpu torch==2.16.0+cpu
uv pip install --python hybrid-cls-v2-analysis/.venv/Scripts/python.exe `
  numpy==2.5.5 pytest==9.2.0 psutil==7.2.2 pypdf==7.4.2
```

Full installed CPU versions are in [requirements-lock.txt](requirements-lock.txt). Later optional artifact/browser tooling is in [requirements-tooling-lock.txt](requirements-tooling-lock.txt). These are captured platform environments, not a portable transitive GPU lock. To install the full snapshot with pip, use the CPU index as an extra source so the `+cpu` torch version can be resolved; review the pinned package list for your platform. The original run used uv's resolver and the environment receipt captures actual versions.

## Execute upstream CPU checks

```powershell
$analysisPython = './hybrid-cls-v2-analysis/.venv/Scripts/python.exe'
& $analysisPython hybrid-cls-v2-analysis/experiments/run_all.py `
  --only pytest quickstart structural parity generative independent
& $analysisPython -c "import sys;sys.path.insert(0,'hybrid-cls-v2-analysis/experiments');from run_all import run,ROOT;run('edge-checks',[sys.executable,str(ROOT/'experiments/edge_checks.py')])"
```

`run_all.py` uses four OpenMP/MKL threads, disables unrelated pytest plugin autoload, supplies PYTHONPATH to the upstream checkout, and writes process logs plus JSON metadata to `benchmark-results`. It samples process-tree RSS every 50 ms. It has a 1200-second job timeout. Jobs run sequentially to avoid deliberately competing with one another for CPU. No editable install or source patch is needed.

`--only` selects jobs; omitting it runs all six main jobs. On reruns, named log/report files are overwritten intentionally. Copy results to a new directory before comparing runs if the original receipts must be preserved. The `environment.json` snapshot and CPU lock are also refreshed by the runner, so preserve the original snapshot for longitudinal comparison.

## Independent checks

`independent_checks.py` compares cold, serialized, warm and conventional-cache tensor sizes at 512/2048/8192 tokens; captures five-query p50s; instruments the empirical regex call; checks configuration dtype; tests same-key reuse and replacement semantics; constructs a selection-capacity boundary; validates Gram norm and quantization error.

`edge_checks.py` compares whole versus chunked prefill behavior for the hybrid scaffold and a pure-GQA configuration, then constructs a critical diff merge that loses an old anchor. The controlled profiles deliberately isolate selector/merge logic. They establish an implementation counterexample, not a measured prevalence in production traffic.

## Inspect artifacts and the demo

```powershell
uv pip install --python hybrid-cls-v2-analysis/.venv/Scripts/python.exe playwright==1.66.1 fonttools==4.69.1
& $analysisPython hybrid-cls-v2-analysis/experiments/inventory.py
& $analysisPython hybrid-cls-v2-analysis/experiments/inspect_artifacts.py
& $analysisPython hybrid-cls-v2-analysis/experiments/verify_demo.py
& $analysisPython hybrid-cls-v2-analysis/experiments/build_knowledge_base.py
& $analysisPython hybrid-cls-v2-analysis/experiments/build_results.py
& $analysisPython hybrid-cls-v2-analysis/experiments/validate_deliverables.py
```

The demo browser test expects an installed Chrome browser; change the launch channel to an available supported local browser if necessary. A browser download is not required on the measured host. Direct invocation produces the semantic verification JSON/screenshots; using `run_all.run(...)` additionally captures a process receipt. `inspect_artifacts` reads PDF text, source/configuration, SVG XML and PNG dimensions, checks paper bibliography keys, and copies author receipts with attribution. It does not rebuild the paper or rerun author GPU results.

## Measurement interpretation

Keep CPU random-model structural behavior separate from language quality. Read [results](../benchmark-results/README.md) before quoting a timing. The legacy parity evaluator uses an expensive full-prefix recompute baseline; the modern five-suite evaluator uses resident incremental caches. Both emit a successful exit on a random model even when task accuracy is zero. A passing run is not automatically a passed quality threshold.
''')

write('experiments/setup-and-failures.md', '''
# Setup, failures, omissions and corrections

## What was installed and executed

The upstream checkout was cloned into a new sibling directory and pinned by hash. It was not patched. The analysis `.venv` contains CPU PyTorch and test/measurement tools; runtime imports use PYTHONPATH. The host is Windows 11, Python 3.12.10, 6 physical/12 logical CPU cores and 16,889,200,640 bytes RAM. Hardware logs show a 4 GiB NVIDIA RTX 3050; no model GPU run was attempted. CPU experiments used four OpenMP/MKL threads.

Actual dependency versions were captured after installation, rather than assumed from minimum requirements. The CPU environment has torch 2.16.0+cpu, NumPy 2.5.5, pytest 9.2.0 and psutil 7.2.2. Browser/PDF tooling was installed afterward and recorded separately.

## Setup failures observed

1. The first `git clone` failed with `Could not resolve host: github.com` in restricted network execution. The network-capable approved retry cloned successfully. No source changes were involved.
2. An initial uv command attempted to resolve torch, numpy, pytest, psutil and pypdf using only the PyTorch CPU wheel index. Resolution failed because pytest was not found there. Splitting torch installation from the default-index utilities resolved this. No upstream dependency conflict was demonstrated.
3. Initial PDF extraction warned that fontTools was needed for CFF Type1 font encodings. The Markdown/TeX remained readable. fonttools was installed, artifact extraction reran, and the clean artifact-inspection log was captured. Mathematical claims use source equations rather than trusting potentially garbled PDF glyphs.
4. The first additional edge-check fixture concatenated one byte too many and failed our own `len(old)==64` assertion. Its raw output and process receipt remain under `edge-checks-initial-fixture-error*`. The fixture now constructs padding from the marker's length, and the check exits 0. This is an analysis-script correction, not a repository test failure.
5. A shell tool-availability query ended with exit 1 because absent commands produced no matches; repository initialization itself succeeded. Cargo/rustc/TeX/BibTeX/rsvg-convert availability is recorded explicitly in inspection-coverage.json. No toolchain was installed globally.

Tool-transcript setup errors above are described from observed tool outputs; formal subprocess benchmark logs begin after the measurement runner was created. These notes are not fabricated raw terminal captures. All reported experiment outputs have their actual captured log files.

## Hardware/artifact boundaries

The specified 35B GPU model and 48 GiB L40S environment do not fit the measured host's 4 GiB VRAM. GPU/Docker acceleration, multi-session concurrency claims and real-model answer quality were not reproduced. The external model revision page was inaccessible through the web tool. That failure does not establish anything about checkpoint validity.

The original trained 10.72M toy study, raw blind split/training assets and corpus measurements referenced by author prose are not included in the checkout; the figure generator embeds result constants. Synthetic probability fixtures and generated filler text are clearly labeled and cannot replace these missing artifacts. A real pretrained 0.5B six-domain experiment was not run: its original study script/data are absent, and the available benchmark CLI uses GPU mode for external checkpoints. No missing experiment is marked reproduced.

No external source messages were sent, no upstream pull request was opened, and no upstream source changes were made. Research notes, additional checks and the interactive demonstration live only in the analysis repository.
''')

write('README.md', '''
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
''')
print('Built results, experiment instructions, setup notes, and entry README.')

trace=read('worked-trace.json')
reg=trace['register'];sess=trace['session'];result=trace['result']
write('source-code-analysis/worked-trace.md',f'''
# Worked input-to-output trace

This concrete trace was captured by [worked_trace.py](../experiments/worked_trace.py); its [JSON](../benchmark-results/worked-trace.json) and [terminal log](../benchmark-results/logs/worked-trace.log) are actual outputs. It uses a seeded random width-32 hybrid mini-model, not a pretrained code assistant. An extra routing pass exposes ephemeral structures for teaching; its timings are not used as a performance benchmark.

## 1. Input text becomes byte tokens

```python
def allow(score):
    return score >= 80
```

The UTF-8 byte tensor has shape `{trace['input_token_shape']}`: one sequence and 41 byte tokens. This byte tokenizer has a 256-entry vocabulary. The query `{trace['query']}` has shape `{trace['query_token_shape']}`. With a BPE tokenizer those lengths and offsets would differ.

## 2. Routing makes a temporary profile

The captured noise-shed ratio is `{trace['profile']['noise_shed_ratio']}` and hidden summary has shape `{trace['profile']['hidden_summary_shape']}`. The structural extractor finds one `signature` record, symbol `allow`, character/token span `[0,18)`, with candidate score 52. This particular `return score >= 80` line is not a literal boolean return or a comparison inside an `if` statement, so it is not independently pinned as that kind of AST anchor in this trace.

The model is random, so the intrinsic calibration guard should not be interpreted as real semantic understanding. This short source still fits in the non-noise token buffer in full. The example therefore demonstrates API flow, not a test of finding a buried predicate in a large file.

## 3. Adaptation packs low-rank factors

The planner selects rank `{reg['adapter_rank']}` across `{reg['target_modules']}` projection modules. One TTT step runs for this one short active chunk. Packed adapter/scales use `{reg['neocortex_bytes']:,}` bytes. The byte allocation is an upper budget; the planner does not fill every available byte.

## 4. Episodic storage keeps the entire short source

There are `{reg['valid_episodic_tokens']}` valid tokens in a fixed 128-token buffer. Buffer, valid-length and spill payload use `{reg['hippocampus_bytes']:,}` bytes. Total cold tensor payload is `{reg['tensor_bytes']:,}` bytes, much larger than this 41-byte source because the fixed adapter capacity is paid even for short inputs. This illustrates why short single-shot requests often favor normal inference.

## 5. Activation expands the state

Floating CPU adapters occupy `{sess['adapter_tensor_bytes']:,}` bytes. The packed excerpt cache occupies `{sess['packed_cache_bytes']:,}` bytes. The reachable warm-session tensor total is `{sess['total_tensor_bytes']:,}` bytes. The model and per-query working tensors are additional. The excerpt prefill counter is one, and query counter is one after this request.

## 6. Query produces logits, not a code execution verdict

The core result has logits shape `{result['logits_shape']}`: one sequence, nine query positions, 256 vocabulary logits per position. `used_session_kv_cache` is `{result['used_session_kv_cache']}` and spill status is `{result['spill']['status']}`. A caller could sample or greedily decode a next token from the final position; the observed random-model top token ID is `{result['top1_token_id']}`.

That token ID is not the answer to evaluating `allow(80)`. The engine does not execute source code, prove the predicate, or turn logits into a trustworthy semantic verdict. Its public core API returns model distributions and routing metadata. A pretrained model, task framing, generation loop, evaluation criteria and an enforced fallback policy are separate layers.
''')

# Keep generated navigation and exported figure discoverable.
diagram=ROOT/'diagrams/README.md'
diagram.write_text(diagram.read_text(encoding='utf-8')+'\n## Exported local measurement figure\n\n![Independent CPU memory and latency](measured-cpu-memory-and-latency.png)\n\n[SVG export](measured-cpu-memory-and-latency.svg) · [Source data CSV](../benchmark-results/independent-memory.csv) · [Plot script](../experiments/plot_results.py). The two panels use different stated mini-model configurations and must not be pooled as one performance series.\n',encoding='utf-8')
walk=ROOT/'source-code-analysis/README.md'
walk.write_text(walk.read_text(encoding='utf-8')+'\n## Concrete example\n\nFollow the [captured 41-token worked trace](worked-trace.md) from source text through routing, packing, activation and query logits.\n',encoding='utf-8')

roundtrip=read('configuration-roundtrip.json')
table=['# Functional persistence check','','A normal register serialization/deserialization was executed without modifying its bytes. This checks configuration interoperability, not cryptographic strength. [Script](../experiments/configuration_roundtrip.py), [JSON](../benchmark-results/configuration-roundtrip.json), and [raw log](../benchmark-results/logs/configuration-roundtrip.log) are included.','','| Field | Before | After |','|---|---|---|']
for name,values in roundtrip['configuration'].items():table.append(f"| `{name}` | `{values['before']}` | `{values['after']}` |")
table += ['', 'Tensor payload size is preserved, but the selected omitted fields revert to defaults. The source serialize method enumerates a subset of configuration keys, then deserialize constructs CLSV2Config from those keys and its remaining defaults. This need not change a query made with an already existing engine configuration, but it matters when callers use restored.config to recreate the engine or apply further updates.', '', 'A complete persistence format should define which operational fields are durable, record a schema/config version, preserve model/tokenizer/source identity metadata through the application, and test behavioral as well as payload roundtrips. This check makes no claim about defeating authentication or replacing established cryptographic libraries.']
write('source-code-analysis/persistence.md','\n'.join(table))
