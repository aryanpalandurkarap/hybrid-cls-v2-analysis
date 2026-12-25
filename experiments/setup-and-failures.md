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
