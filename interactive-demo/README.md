# Offline memory laboratory

Open [index.html](index.html) in Chrome, Edge, or another modern browser. No server, CDN, account, API key, model weights, or network requests are required.

The controls change an **analytical KV payload formula** and a user-chosen **cold budget ceiling**. They do not predict the project's rank choice, actual occupied memory, or answer accuracy. The measured CPU table below the diagram comes directly from `benchmark-results/independent.json` and stays fixed when formula controls change.

The four architecture buttons explain routing, LoRA, episodic selection and spill. This is an educational visualization, not an implementation of model training/inference. The source code and measured limitations are in the surrounding knowledge repository.

Headless browser validation is captured in `benchmark-results/demo-verification.json`; screenshots are saved under `diagrams/`. The test checks formula values, controls, stage selection, source-data correspondence, offline behavior, and narrow-layout overflow.
