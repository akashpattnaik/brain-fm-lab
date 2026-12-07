# Brain FM (EEG/iEEG) Exploration Repo: Plan

## Context
Private GitHub repo to explore open-source EEG/iEEG foundation models (HF-hosted), reproduce published benchmarks on OpenNeuro and other open data, and build a clean data-management layer comparing EDF vs NWB vs Zarr. Hydra configs, data versioning, and in-repo docs that capture decisions, Claude conversations and next steps.
Constraints: Apple Silicon laptop (MPS), free cloud GPUs only (Colab/Kaggle/HF Spaces/Lightning free tier).
Choices made: goal = learn + benchmark; versioning = compare DVC and DataLad; tracking = W&B (free).

## What you may be missing (the gaps)
1. **Licensing and data-use terms.** Check model weight licenses (some are non-commercial) and dataset licenses (CC0 vs CC-BY vs DUA). Some "open" data needs registration or a DUA (TUH EEG corpus, Brain Treebank). Record each in `docs/licenses.md`. Note OpenNeuro is not where the most-cited FM benchmarks live (TUAB/TUEV are TUH; SEED needs a request form), so plan for non-OpenNeuro sources too.
2. **Reproducibility is the hard part.** Published numbers depend on exact preprocessing (filter band, resampling rate, e.g. 200 Hz for LaBraM/CBraMod, channel montage/ordering, patching, normalization units), splits (subject-wise vs random), and metrics (balanced accuracy, AUROC, PR-AUC, Cohen's kappa). Pin these per model in configs. Expect to land within a few points, not exactly.
3. **Leakage and split design.** Subject-wise (and for iEEG, patient-wise) splits, no windows from the same recording across train/test, fixed seeds, several seeds with CIs. Define splits as versioned artifacts (CSV/JSON manifests), not code.
4. **Evaluation protocol, since compute is limited.** Use frozen-encoder linear probing, then light fine-tuning (LoRA/last layers) in the cloud. Always include non-FM baselines (EEGNet, ShallowConvNet, EEGConformer via Braindecode; plain band-power + logistic regression/XGBoost) so you can tell whether the FM adds anything. Many published FM gains shrink against well-tuned baselines.
5. **iEEG is a different regime.** Variable electrode counts/locations per patient, no standard montage, bipolar vs common-average referencing, line noise and sampling rates up to 1-2 kHz, and clinical annotations (seizure onset). EEG-pretrained models do not transfer by default. Plan a channel-handling strategy (per-channel tokenization, as in PopT/BrainBERT-style models, or channel-independent processing) and decide early whether iEEG is in scope for v1. iEEG.org and OpenNeuro iEEG-BIDS sets (e.g. the Penn/Mayo epilepsy sets) are options; check current availability.
6. **BIDS as the organizing layer.** OpenNeuro data is BIDS (EDF/BrainVision/EEGLAB/FIF inside). Use `mne-bids`/`pybids` to read it. Treat BIDS raw as the source of truth and EDF/NWB/Zarr as derived storage variants under comparison.
7. **Fair storage comparison needs defined criteria.** Measure: on-disk size (with/without compression), write time, full-read time, random-window read throughput (what training dataloaders do), partial-channel reads, metadata fidelity (annotations, channel info, units, electrode locations), tool support (MNE, Braindecode, viewers), cloud/object-store friendliness, and versioning friendliness (chunk-level dedup in Zarr vs whole-file in EDF). Expect: EDF is simple and universal but has no rich metadata and a 16-bit limit; NWB is rich and iEEG-aware (DANDI ecosystem) but heavy; Zarr is best for ML throughput and cloud but needs conventions (e.g. Zarr v3, sharding) and has little viewer support. Likely outcome: BIDS/EDF for archival, Zarr for training cache, NWB for sharing/iEEG metadata.
8. **Viewing.** Decide viewers now: MNE-Python browser (`raw.plot`), `mne-qt-browser`, EDFbrowser, Neurosuite/other NWB viewers (NWB Widgets, Neurosift), and a tiny custom Zarr viewer (napari or a Plotly script). Viewing support is part of the comparison.
9. **Versioning strategy (DVC vs DataLad).** Version raw (pointer to OpenNeuro tag/DOI plus checksum), derived caches, split manifests, and model checkpoints. DataLad is native to OpenNeuro (git-annex), DVC integrates better with Hydra pipelines. Run both on one dataset and record friction, storage cost, and remote options (free: HF datasets/Hub, Google Drive, GitHub LFS is too small and should not be used for data). Never commit data to git.
10. **Config design with Hydra.** Config groups: `dataset/`, `preprocess/`, `storage/` (edf|nwb|zarr), `model/`, `task/`, `train/`, `compute/` (laptop-mps|colab|kaggle). Use `hydra-zen` or structured configs for typing, a `multirun` sweep for the storage x model grid, and log the resolved config to W&B plus the git SHA and data version hash on every run.
11. **Compute logistics.** Laptop: MPS has op gaps (set `PYTORCH_ENABLE_MPS_FALLBACK=1`); good for preprocessing, tests, small probing. Free GPUs: Kaggle (about 30 h/week, T4/P100), Colab free (T4, session limits), Lightning Studios free credits, HF ZeroGPU (inference demos only). Design runs to be short and resumable with checkpoints on a persistent remote, and cache preprocessed features (embeddings extracted once, then reuse for probing).
12. **Environment management.** Use `uv` with a lockfile, a separate cloud-bootstrap script, and a smoke-test config that runs in under 2 minutes. Avoid dependency conflicts: some FM repos pin old torch/numpy. Isolate per-model wrappers behind a common interface.
13. **Model integration reality.** Many FMs (LaBraM, CBraMod, BIOT, EEGPT, REVE, LUNA, etc.) release code on GitHub and weights on HF or Drive, not as `transformers` models. Plan an adapter layer (`models/<name>.py` with `encode(x, ch_names, sfreq)`) and a model card file per model (paper, repo, weights URL, license, pretraining data, expected input spec, reported numbers). Verify the current list and licenses before committing, since this field moves fast. Also check Braindecode and MOABB, which now bundle several models/benchmarks, and the EEG-FM-Bench-style community benchmarks.
14. **Pretraining-data overlap.** Many FMs pretrain on TUH EEG; evaluating on a test set that overlaps pretraining data inflates results. Note this per benchmark.
15. **PHI/privacy.** OpenNeuro is de-identified, but iEEG data with clinical info warrants care. Keep the repo private, add `.gitignore` for data and secrets, use `pre-commit` with secret scanning (gitleaks). Per your global rule, keys such as `WANDB_API_KEY`/`HF_TOKEN` only via env or `.env` (gitignored).
16. **Docs as a first-class system.** See structure below. Lightweight ADRs (architecture decision records) capture "what and why" for each tool. Keep Claude conversation logs as curated summaries, not raw dumps (raw transcripts can leak paths or keys).
17. **Testing and CI.** Small unit tests on preprocessing (shape, sfreq, channel order), a golden-sample test per model adapter, `ruff` + `pytest` + `pre-commit`; GitHub Actions on the private repo (limited free minutes) running only the smoke tests.
18. **Scope control.** Pick 2-3 models x 2-3 tasks for v1. A mature benchmark list is long; a narrow vertical slice finished beats broad half-working code.

## Package organization: uv workspace + PEP 420 namespace packages
Recommendation: a monorepo that is a **uv workspace**, where each module is its own installable distribution sharing the `brainfm` import namespace (PEP 420: no `__init__.py` in the shared `brainfm/` directory). This gives independent versioning, dependencies and tests per module, while keeping one repo, one lockfile and one docs tree.

Why it fits you: you want to update specific modules independently, and model repos pin conflicting torch/numpy versions. Per-package dependency declarations make that explicit.

Packages (start with these; split further only when it hurts):
- `brainfm-core`: typed config schemas, shared types (`Recording`, `Window`), logging, hashing/provenance utils. Depends on nothing else here.
- `brainfm-data`: BIDS loading, EDF/NWB/Zarr converters, windowing, splits, viewers. Depends on core.
- `brainfm-models`: adapters + registry, one optional extra per model (`brainfm-models[labram]`, `[cbramod]`). Depends on core.
- `brainfm-eval`: tasks, metrics, baselines, probing/fine-tuning. Depends on core, data, models.
- `brainfm-bench`: storage benchmark harness. Depends on core, data.
- Root project: Hydra `conf/`, experiment entrypoints, docs, DVC/DataLad. Depends on the packages above.

Rules that make it work:
- Dependency direction is one-way (core <- data/models <- eval); enforce with `import-linter` in CI.
- Each package ships its own Hydra config group via a `SearchPathPlugin` or `pkg://brainfm.data.conf`, so configs move with the code. Root `conf/` only holds composition (`experiment/`, `compute/`).
- Namespace-package gotchas to configure up front: mypy `namespace_packages = true` + `explicit_package_bases`, pytest `--import-mode=importlib` with per-package `tests/`, editable installs via uv workspace members, and no stray `__init__.py` at the namespace level.
- Honest caveat: a uv workspace resolves **one lockfile**, so models with truly incompatible pins will not coexist. For those, use `[tool.uv] conflicts` (extras/groups declared as mutually exclusive) or run that model in a separate venv/Colab with its adapter calling out via saved embeddings. Treat "extract embeddings once, then probe" as the isolation boundary.
- Cost: more boilerplate (a `pyproject.toml` per package). Mitigation: a cookiecutter-style template script `scripts/new_package.sh`, and an ADR (`docs/decisions/0002-namespace-packages.md`) recording this trade-off. If it becomes painful in phase 1, collapsing back to one package with the same subpackage names is a cheap move because the import paths are identical.
- Releases: tag per package (`brainfm-data-v0.2.0`), changelog per package, and record package versions in every W&B run next to the git SHA and data hash.

## Proposed repo layout
```
brain-fm-lab/
  README.md
  pyproject.toml            # uv workspace root (members = packages/*)
  uv.lock
  .gitignore  .pre-commit-config.yaml  .env.example
  conf/                     # Hydra composition only
    config.yaml
    experiment/ compute/
  packages/
    core/    pyproject.toml  src/brainfm/core/    tests/
    data/    pyproject.toml  src/brainfm/data/    src/brainfm/data/conf/  tests/
    models/  pyproject.toml  src/brainfm/models/  src/brainfm/models/conf/ tests/
    eval/    pyproject.toml  src/brainfm/eval/    tests/
    bench/   pyproject.toml  src/brainfm/bench/   tests/
  # (no src/brainfm/__init__.py anywhere: PEP 420 namespace)
  scripts/       # cloud bootstrap, new_package.sh, download helpers
  data/          # gitignored; DVC/DataLad managed
  dvc.yaml  (and a datalad/ experiment dir)
  docs/
    README.md                # index
    roadmap.md               # phases, next steps, open questions
    decisions/               # ADRs: 0001-hydra.md, 0002-storage-format.md, ...
    tools.md                 # libraries chosen and why (and rejected)
    models/                  # one card per model
    datasets/                # one card per dataset (license, version, splits)
    benchmarks/              # target numbers vs reproduced, with config hash
    experiments/             # dated experiment logs
    conversations/           # curated Claude session summaries (dated)
    compute.md               # laptop vs cloud notes
    licenses.md
```

## Phases
0. **Bootstrap (day 1):** `git init`, create the private GitHub repo with `gh repo create --private`, uv env, pre-commit, docs skeleton, ADR 0001 (repo conventions).
1. **Data foundation:** pick one small OpenNeuro EEG dataset and one iEEG dataset; download via `openneuro-py` (or DataLad); load with `mne-bids`; validate with the BIDS validator; write splits manifest.
2. **Storage comparison:** converters BIDS -> EDF / NWB (`pynwb`, `mne` NWB exporters) / Zarr; benchmark harness (criteria in gap 7); viewer notes; write ADR with results.
3. **Versioning:** put the same dataset under DVC and DataLad; document the workflow and friction; choose the default, keep the other documented.
4. **Hydra + tracking:** wire configs, W&B logging, smoke-test experiment.
5. **Baselines:** Braindecode baselines and band-power baselines on 1-2 EEG tasks (e.g. motor imagery, sleep staging, or abnormal EEG, whichever is available openly).
6. **FM integration:** adapters for 2-3 models; frozen-embedding extraction (local MPS if feasible, otherwise Kaggle/Colab), linear probe; compare with published numbers.
7. **iEEG extension:** channel-handling strategy; a seizure-detection or state-classification task on iEEG; assess transfer.
8. **Write-up:** benchmarks table, storage recommendation, lessons, next steps.

## Verification
- Phase 0: `gh repo view --json isPrivate` shows `true`; `pre-commit run --all-files` is clean; `uv run pytest` passes.
- Data: `bids-validator` passes; `dvc status` / `datalad status` clean after fetch; re-running from scratch on a clean clone with `dvc pull`/`datalad get` reproduces the identical split manifest hash.
- Storage: the harness emits a CSV of size/time/throughput per format; roundtrip test confirms data equality (within quantization for EDF) and metadata preservation.
- Experiments: `python -m brainfm.run experiment=smoke compute=laptop` finishes in <2 min and logs the resolved config, git SHA and data hash to W&B.
- Benchmarks: each reproduced number appears in `docs/benchmarks/` with paper value, delta, seeds, and config path.

## Open items to verify at implementation time
Current model list and licenses, which benchmark datasets are actually downloadable without a DUA, and the best free remote for DVC/DataLad. I haven't checked any of these online yet, and this area changes quickly.
