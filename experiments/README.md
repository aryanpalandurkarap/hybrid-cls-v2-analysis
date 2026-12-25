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
