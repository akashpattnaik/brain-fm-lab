# Tools and libraries

Format: **choice**: why (rejected: alternatives). Update when a decision changes; big ones get an ADR.

| Area | Choice | Why | Rejected / alternatives |
|---|---|---|---|
| Env/packaging | uv workspace | one lockfile, fast, per-package pyprojects | poetry, conda (heavier) |
| Packaging layout | PEP 420 namespace `brainfm.*` | update modules independently | single package (revisit if painful, ADR 0002) |
| Configs | Hydra + structured configs (dataclasses) | composition, multirun sweeps | plain YAML + argparse, hydra-zen |
| Tracking | Weights & Biases (free) | best UI, hosted | MLflow (local), decide-later |
| Data versioning | one of DVC or DataLad (ADR 0006 pending) | DVC fits pipelines/Hydra; DataLad is OpenNeuro-native | git-lfs (too small); comparing both (v2) |
| EEG IO | MNE-Python, mne-bids, pybids | BIDS-standard | EEGLAB |
| DL baselines | Braindecode, MOABB | maintained benchmarks and models | custom |
| Storage formats | EDF/BDF, FIF, NWB (pynwb), Zarr v3, LMDB or `.npy` | the comparison under study (ADR 0003 pending) | parquet |
| Lint/test | ruff, pytest, pre-commit, gitleaks, import-linter | hygiene + dependency direction | |
