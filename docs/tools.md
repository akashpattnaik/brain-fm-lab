# Tools and libraries

Format: **choice**: why (rejected: alternatives). Update when a decision changes; big ones get an ADR.

| Area | Choice | Why | Rejected / alternatives |
|---|---|---|---|
| Env/packaging | uv workspace | one lockfile, fast, per-package pyprojects | poetry, conda (heavier) |
| Packaging layout | PEP 420 namespace `brainfm.*` | update modules independently | single package (revisit if painful, ADR 0002) |
| Configs | Hydra + structured configs (dataclasses) | composition, multirun sweeps | plain YAML + argparse, hydra-zen |
| Tracking | Weights & Biases (free) | best UI, hosted | MLflow (local), decide-later |
| Data versioning | DVC (ADR 0006) | fits derived caches driven by Hydra | DataLad, git-lfs (too small) |
| Foundation model | Universal Brain Model (ADR 0007) | takes iEEG with 3D positions; open weights | EEG-only models |
| Spike detection | Janca (`brainmaze-eeg`); AiED ported but not run in this phase (ADR 0009) | licensed and importable | Falach code, SpikeNet2, `FC_toolbox` |
| Probe and metrics | scikit-learn logistic regression, patient bootstrap | simple, same for every method (ADR 0011) | deep probes |
| Atlas | fsaverage `aparc+aseg` | already in MNE, non-commercial research allowed | Brainnetome, AAL |
| EEG IO | MNE-Python, mne-bids, pybids | BIDS-standard | EEGLAB |
| Storage formats | BIDS/EDF raw; Parquet tables; safetensors for model outputs (ADR 0010) | raw is fast enough; derived files are typed and few | converting raw signals, Zarr, HDF5, CSV |
| Lint/test | ruff, pytest, pre-commit, gitleaks, import-linter | hygiene + dependency direction | |
| 3D brain figures | PyVista (VTK), fsaverage pial surface | see-through surface that shows depth contacts; renders off screen | nilearn glass brain (flat), matplotlib 3D |
