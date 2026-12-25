# Dependency and execution review

The upstream repository was read before its Python entry points were executed. AST indexing parsed source without importing it. The reviewed CPU paths import PyTorch/NumPy and local modules, create synthetic text/tensors, run model forwards/backwards, and write selected output files. They do not fetch model weights in dry-run mode. GPU paths are separate and can fetch models and adapters.

| Surface | Declared or observed dependency | Investigation treatment |
|---|---|---|
| Root build | setuptools ≥68 | Read pyproject; avoided editable install so checkout stays clean |
| Core runtime | torch ≥2.2, numpy ≥1.24, Python ≥3.10 | Installed CPU wheels into analysis `.venv`; imported sibling checkout through PYTHONPATH |
| Upstream tests | pytest ≥8 | Ran all 34 with third-party pytest autoload disabled |
| GPU extra | transformers ≥4.45, accelerate ≥0.34 | Not needed for synthetic CPU paths; not installed for a 35B run |
| GPU optional loaders | unsloth, bitsandbytes, peft and model-specific code | Inspected imports/loading branches; not executed |
| Rust helpers | standard library, edition 2021 | Cargo unavailable on host PATH; source inspected, tests not run |
| Figure generator | Python stdlib, optional rsvg-convert | Static SVG generation only, output redirected into analysis |
| Paper build | pdflatex, bibtex, TeX packages, Make | Not a CPU benchmark; original PDFs parsed; LaTeX/bibliography checked structurally |
| Analysis measurement | psutil | 50 ms RSS sampling, process+descendants |
| Analysis document inspection | pypdf, fonttools | Read supplied PDFs; fonttools resolved initial font warnings |
| Demo verification | playwright with installed Chrome/Edge | Headless local-file checks; no browser download required |

The environment is an isolated dependency environment, **not an OS security sandbox**. The CPU entry points ran as the normal user after inspection. This distinction matters for any third-party project. The networked wheel installations used package registries; model/dataset downloads were not performed.

The first clone attempt could not resolve github.com under restricted network execution. An approved network-capable retry succeeded. An initial single-index install attempt failed because pytest was not on the PyTorch CPU wheel index. Installation was split between the CPU torch index and the default package index and then succeeded. These setup failures are recorded in [setup notes](../experiments/setup-and-failures.md); they are not upstream test failures.

Root and nested packaging versions disagree (1.2.0 versus 1.1.0), runtime `__version__` is 1.1.0, Rust manifest says 1.0.0, and documents mention several historical release labels. Lower-bound dependencies are not a locked reproducible GPU environment. The analysis captures the actual CPU versions, hardware, commands and commit. [pyproject.toml](https://github.com/Symbolia-Assurance/hybrid-cls-v2/blob/a04ce55df8183e02a0ca57994172657daa39e045/pyproject.toml) [hybrid_cls_v2/pyproject.toml](https://github.com/Symbolia-Assurance/hybrid-cls-v2/blob/a04ce55df8183e02a0ca57994172657daa39e045/hybrid_cls_v2/pyproject.toml) [hybrid_cls_v2/__init__.py](https://github.com/Symbolia-Assurance/hybrid-cls-v2/blob/a04ce55df8183e02a0ca57994172657daa39e045/hybrid_cls_v2/__init__.py)

`docker/Dockerfile.gpu` starts from an NGC PyTorch image, apt-installs build tools, and pip-installs minimum-version kernel/transformer packages with no immutable complete dependency lock. Its advertised throughput improvements are comments/projections, not checked-in measurements produced by building the image here. CI runs Ubuntu/Python 3.11, CPU tests, demo and dry-run benchmarks, plus separate Rust tests. The local investigation ran Windows/Python 3.12.10. [docker/Dockerfile.gpu](https://github.com/Symbolia-Assurance/hybrid-cls-v2/blob/a04ce55df8183e02a0ca57994172657daa39e045/docker/Dockerfile.gpu) [.github/workflows/ci.yml](https://github.com/Symbolia-Assurance/hybrid-cls-v2/blob/a04ce55df8183e02a0ca57994172657daa39e045/.github/workflows/ci.yml)

The license files are custom `LicenseRef-MITNC-1.0` text with an excluded-party restriction. Treat the exact license file as part of adoption review; the name is not equivalent to the standard MIT license. This report describes the repository contents and does not resolve legal applicability. Upstream notices are retained alongside copied author receipts/assets.
