# Brain FM (EEG) Exploration Repo: Plan v2

Reconciled with the repo on 2026-12-07 ([ADR 0004](decisions/0004-v1-scope.md)). The v1 plan is in git history (commit d860044).

## Context
Private GitHub repo to explore open-source EEG foundation models (FMs), reproduce benchmark numbers on open data, and build a clean data layer. Hydra configs, data versioning, W&B tracking, and in-repo docs that record decisions, Claude session summaries and next steps.
- **Constraints:** Apple Silicon laptop (MPS); free cloud GPUs only (Kaggle, Colab free, Lightning free credits).
- **Goal:** learn + benchmark.
- **Tracking:** W&B (free tier, private project).

## v1 scope (hard limits)
- **Harness:** 1 existing benchmark harness (EEG-FM-Bench, NeuralBench-EEG, OmniEEG-Bench or AdaBrain-Bench; choose in Phase 0, ADR 0005). Reproduce against it first, then write our own adapter and match it.
- **Models:** 2 FMs. Candidates: CBraMod, LaBraM, BIOT, EEGPT, REVE. Pick by: weights downloadable without gating (or gating we can get), license allows our use, harness support, fits a T4 for embedding extraction.
- **Tasks:** 2 EEG tasks on openly downloadable data (no DUA). Candidates: motor imagery via MOABB (e.g. BNCI2014_001), sleep staging (Sleep-EDF, PhysioNet), seizure detection (CHB-MIT, PhysioNet). Prefer tasks the harness and both FMs report on.
- **Baselines (always):** EEGNet, ShallowConvNet (Braindecode); band-power + logistic regression / XGBoost.
- **Eval protocol:** frozen-encoder linear probe first; light fine-tuning (last layers or LoRA) only after probing works.
- **Out of scope:** iEEG, DVC vs DataLad comparison, TUH/SEED and other DUA or request-form datasets, pretraining.

## Ground rules
1. **Licensing and access.** Record every model (weights license, gating) and dataset (license, DUA/registration) in `licenses.md` before use.
2. **Reproducibility.** Pin per-model preprocessing in configs: filter band, resampling rate (e.g. 200 Hz for CBraMod/LaBraM), reference, montage and channel order, patch length, normalization and units. Pin splits and metrics (balanced accuracy, AUROC, PR-AUC, Cohen's kappa as the task requires).
3. **Leakage.** Subject-wise splits; no windows from one recording on both sides; splits stored as versioned CSV/JSON manifests, not computed in code.
4. **Pretraining-data overlap.** Each model card lists pretraining datasets. Flag overlapping evaluation tasks (e.g. some BIOT checkpoints were pretrained on CHB-MIT and TUAB) and report those results separately.
5. **Seeds.** At least 3 per result; mean ± std or a CI.
6. **Secrets and privacy.** Repo private. `data/`, `.env`, caches and checkpoints gitignored. `WANDB_API_KEY` / `HF_TOKEN` only via env or `.env`. gitleaks in pre-commit. No data in git or GitHub LFS.
7. **Docs are first-class.** ADR per tool decision; curated, dated session summaries, never raw transcripts.
8. **Field moves fast.** Verify model list, weights URLs, licenses and harness support at implementation time.

## Repo layout
uv workspace with namespace packages ([ADR 0002](decisions/0002-namespace-packages.md)). v2's modules map onto it:

| Plan module | Location | Contents |
|---|---|---|
| (shared) | `packages/core` | structured config dataclasses, types, hashing/provenance, logging |
| data | `packages/data` | BIDS/MOABB loaders, windowing, split manifests, cache writer |
| viz | `packages/data` (`brainfm.data.viz`) | viewers |
| models | `packages/models` | adapters `encode(x, ch_names, sfreq) -> embeddings` + registry |
| tasks, eval | `packages/eval` (`brainfm.eval.tasks`) | task definitions, metrics, linear probe, fine-tune, baselines |
| harness | `packages/eval` (`brainfm.eval.harness`) | thin wrapper around the external harness |
| bench | `packages/bench` | storage benchmark (Phase 5), separate from model runs |

Outside the packages: `conf/` (all Hydra groups), `scripts/` (cloud bootstrap, downloads), `data/` (gitignored), `docs/`.

**Model card fields** (`docs/models/`): paper, code repo, weights URL, access (open/gated), license, pretraining datasets, expected input (sfreq, channels, window length, units), reported numbers, harness numbers.

**Dataset card fields** (`docs/datasets/`): source and version/snapshot, license, access requirements, subjects, sfreq, channels, task labels, split manifest path and hash.

## Hydra config design
- Groups in root `conf/`: `dataset/`, `preprocess/`, `model/`, `task/`, `train/`, `compute/` (`laptop-mps` | `kaggle` | `colab`), `experiment/`. No `storage/` group.
- Structured configs (dataclasses) for typing; one approach only.
- Every run logs to W&B: resolved config, git SHA, package versions, data version (manifest hash), seed.
- `experiment=smoke` runs in under 2 minutes on the laptop.

## Compute and environment
Quotas and workflow: [compute.md](compute.md).
- `uv` with lockfile; `scripts/bootstrap_cloud.sh` for Kaggle/Colab.
- If an FM repo pins old torch/numpy, vendor only the model definition into `packages/models/src/brainfm/models/<name>/`.
- CI (GitHub Actions, limited minutes): ruff + pytest + smoke test only.

## Phases
- **0. Bootstrap.** Scaffold (done). Verify `uv sync`, tests, pre-commit. Research current open EEG FMs and the four harnesses (supported models, tasks, install weight, maintenance). ADR 0005: harness, 2 models, 2 tasks, reproduction tolerance. ADR 0006: versioning tool (DataLad if raw data is mostly OpenNeuro; DVC if mostly derived caches driven by Hydra).
- **1. Vertical slice, baseline (task 1).** Download data; dataset card and license entry; one canonical training cache (per-window `.npy`/Zarr); subject-wise split manifest, versioned; Hydra + W&B wired and `experiment=smoke` passing; EEGNet and band-power + LR, 3 seeds.
- **2. Vertical slice, first FM (task 1).** Run FM #1 through the harness and record the number; write our adapter; extract embeddings (Kaggle if MPS is too slow); linear probe; compare ours vs harness vs paper vs baselines.
- **3. Full v1 grid.** FM #2, task 2, ShallowConvNet; light fine-tuning for the better FM on one task if probing is solid; mark overlap results.
- **4. Versioning hardening.** Clean clone + `datalad get` / `dvc pull` reproduces identical caches and manifest hashes; document in `tools.md`.
- **5. Storage study** ([ADR 0003](decisions/0003-storage-format.md)).
- **6. Write-up.** Benchmarks table, storage recommendation, lessons, v2 roadmap.

## v2 backlog
- iEEG: channel handling (per-channel tokenization, PopT/BrainBERT-style), referencing, high sampling rates, clinical annotations; open iEEG-BIDS sets on OpenNeuro.
- DVC vs DataLad comparison on one dataset.
- DUA/registration datasets (TUAB/TUEV, SEED).
- More models/tasks via the harness.

## Definition of done (v1)
- **Reproduced** = our number, mean over 3 seeds, within the tolerance set in ADR 0005 (e.g. ±2 points balanced accuracy) of the harness number.
- Every result in `benchmarks/` lists: paper value, harness value, our value, delta, seeds, config path, data manifest hash, overlap flag.
- Each FM is reported next to the best baseline on the same split.

## Verification
- Phase 0: `gh repo view --json isPrivate` shows true; `uv run pre-commit run --all-files` clean; `uv run pytest` passes.
- Data: clean clone + fetch reproduces identical split manifest hash.
- Experiments: `uv run python -m brainfm.eval.run experiment=smoke compute=laptop-mps` finishes in under 2 min and logs the items above to W&B.
- Storage: harness writes a CSV per format; round-trip tests check signal equality (within quantization for EDF) and metadata preservation.

## Open items to verify at implementation time
Open EEG FM list, weights, licenses, gating; which harness is maintained, installs on uv/MPS and covers the chosen models and tasks; which datasets download without a DUA; free-tier terms for Kaggle, Colab, Lightning; best free remote for the versioning tool (HF Hub datasets, Google Drive).
