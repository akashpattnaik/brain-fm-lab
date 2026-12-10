# iEEG seizure localization: Plan v3

Adopted 2026-12-10 ([ADR 0007](decisions/0007-rescope-ieeg-localization.md)). Earlier plans are in git history (v1 d860044, v2 c43d451).

## Context
**Question:** does Meta's Universal Brain Model (UBM) localize seizure-generating contacts better than electrode position alone and interictal spike rate?
- **Use:** non-commercial research only. Nothing here informs patient care.
- **Keep:** the data-versioning and Hydra/W&B setup.
- **Constraints:** Apple Silicon laptop; free cloud GPUs; open data only.

## Scope (hard limits)
- One model (UBM base), one task (per-contact seizure localization), open iEEG datasets listed below.
- First round: HUP, onset-zone labels. Resected-contact labels and pediatric transfer come after the write-up.
- Out of scope: scalp EEG tasks, other foundation models, the NeuralBench harness reproduction, the storage-format comparison, DUA or request-form data, pretraining or fine-tuning.

## Dataset evaluation (checked 2026-12-10)
"License" is what the dataset itself declares.

| Dataset | License | Patients | Onset zone | Resection | Outcome | Coordinates | Role |
|---|---|---|---|---|---|---|---|
| [HUP, ds004100](https://openneuro.org/datasets/ds004100) | CC0 | 58 (SOZ and resection marks in 56) | yes | yes | 36 good / 22 poor | yes | **Primary** |
| [Pediatric, ds005398](https://openneuro.org/datasets/ds005398) | CC0 | 185 (135 Detroit, 50 UCLA) | column in all; positive contacts in 146 | in 170 | known in 162 | yes (MNI152) | **External cohort** |
| [Zurich HFO, ds003498](https://openneuro.org/datasets/ds003498) | CC0 | 20 | not in sidecars | spreadsheet | 15 good / 5 poor (via Omni table) | no | Not usable for the spatial null |
| [Fragility, ds003029](https://openneuro.org/datasets/ds003029) / ds003876 | CC0 | 37 / 39 with files | yes / yes | yes | partial or external | no | Not usable for the spatial null |
| [Spike-annotated, Falach (nm000360)](https://github.com/nemarDatasets/nm000360) | CC BY-NC 4.0 (Figshare record conflicts) | 25 | yes | not found | not found | 18 of 25 | **Spike detector validation only** |
| [Omni-iEEG](https://huggingface.co/datasets/Omni-iEEG/Omni-iEEG) | **none declared** on Hugging Face (NeuralBench code says CC-BY-4.0) | 328 | most | most | most | no | Exclude; it largely repackages the sets above |
| IEEG.org, MNI atlas, SWEC-ETHZ | terms not readable | | | | | | Not cleared |

- **Size:** HUP interictal EDFs are 5.5 GB (113 files, 57 patients), fine on the laptop. Pediatric raw files are 110 GB; there is 83 GB free, so stream per subject or use cloud.
- **HUP caveat:** the sidecar says coordinates are in metres, fsaverage; the values look like millimetres and the README says ICBM152. Verify before use.
- **Not checked:** HUP license terms beyond `dataset_description.json`; the Zurich spreadsheet contents.

## The model
[UBM base](https://huggingface.co/facebook/universal-brain-base): ungated weights CC BY-NC 4.0, code MIT. iEEG input is 500 Hz, 0.1-200 Hz, 8 s windows, with 3D MNI positions; output is one 768-d token per contact per 0.5 s.

Two things shape the experiment:
1. **It has seen these patients.** Its pretraining config and [leakage audit](https://github.com/facebookresearch/universal-brain/blob/main/universal_brain/neuralbench_holdout.py) show HUP and Detroit patients' recordings under several study names, and the Zurich and fragility sets too. Pretraining used no clinical labels, but results are not "unseen patient" results. The 50 UCLA patients did not appear in the overlap map; confirm that. The public checkpoint used a subset of studies, and which ones is unconfirmed.
2. **It receives electrode position**, so it could rediscover the spatial null by itself.

## Experiment design
Frozen in [ADR 0008](decisions/0008-localization-protocol.md).
**Primary question (one test):** on HUP onset-zone contacts, does null + UBM beat the position-matched null in per-patient AUROC (paired patient-level bootstrap, 95% interval above zero)?
**Key secondary:** does null + spikes + UBM beat null + spikes? Everything else is exploratory and labelled so.

**Staging**
- **Core:** HUP, onset zone.
- **Then:** resected contacts in good-outcome patients (36), and pediatric transfer. Neither starts until the core result is written up.

**Recording limits (measured 2026-12-10)**
- HUP interictal data is short: median 10 minutes per patient (range 5-40), at 256-1024 Hz, with no stated reference or sleep state. Conrad used whole admissions, so the spike comparator is weaker here. Report this, and test spike-rate stability between a patient's two clips.
- Pediatric clips are about 5.6 minutes median, in sleep, mostly 1000-2000 Hz.

**Preprocessing (fixed in config before results)**
- Drop non-brain and bad channels (HUP files include scalp and EKG channels).
- One reference for all methods and cohorts: common average primary, bipolar as sensitivity check (pediatric files are already average-referenced).
- Same contacts and same time windows for every method. Rules for artifacts, line noise and white matter. 256 Hz files are flagged, since resampling adds nothing above 128 Hz.

**Comparators**
- **Null, Conrad version:** coarse region + electrode density.
- **Null, position-matched:** the same MNI x, y, z that UBM receives, fit nonlinearly across patients. Without this, UBM has an unfair advantage.
- **Spikes:** rate per contact, from the detector chosen below.
- **Band power + logistic regression:** shows whether a foundation model adds anything over simple features.
- **Untrained UBM** (same architecture, random weights, 3 seeds): separates pretraining from architecture and position.
- **UBM position controls:** blanked and shuffled positions.

**Evaluation**
- Leave-one-patient-out, regularization chosen inside the training patients, manifests in `splits/`.
- Contact is the unit of prediction, patient is the unit of statistics.
- Per-patient AUROC and PR-AUC; results split by SEEG (38) and ECoG (20).
- Sample size is modest (56 patients). Estimate the smallest detectable AUROC gain from the null's per-patient spread before running UBM, and report it.
- Position terms and atlas labels are approximate: HUP has MNI coordinates only, no patient imaging.

**Overlap:** results are "patients seen without labels during pretraining". Resolve which studies the public checkpoint used, and whether the UCLA patients are clean, before the run.

## Spike detector
No agreed state of the art was found; candidates and the selection rule are in [ADR 0009](decisions/0009-spike-detector.md).

## Data, configs, tracking
- Raw BIDS data under `data/` (gitignored), pinned by OpenNeuro snapshot and checksum; derived caches and embeddings under DVC ([ADR 0006](decisions/0006-versioning-tool.md)).
- Hydra groups in root `conf/`: `dataset/`, `preprocess/`, `model/`, `task/`, `compute/`, `experiment/`; structured configs in `brainfm.core`.
- Every run logs to W&B: resolved config, git SHA, package versions, data version hash, seed.
- Layout ([ADR 0002](decisions/0002-namespace-packages.md)): loaders and split manifests in `brainfm.data`; UBM adapter in `brainfm.models`; spikes, nulls, probes and metrics in `brainfm.eval`.

## Steps (one PR each; the user merges)
1. Docs rescope.
2. Spike detectors: Janca and AiED, scored on Falach.
3. Feasibility on 5 HUP patients: install `universal-brain` (needs neuroai 0.5.0; replaces `neuralbench==0.4.0`), match channel names to coordinates, embed on MPS or CPU, time it. Re-plan if it fails.
4. Data layer: BIDS loader, channel and label table, DVC, split manifests, `conf/{dataset,preprocess}`.
5. Baselines: both spatial nulls, spikes, band power; W&B and `experiment=smoke`.
6. UBM and its controls; core comparison in `benchmarks/`.
7. After the write-up: resected-contact labels, then pediatric transfer.

## Verification
- `uv run pytest` and `uv run pre-commit run --all-files` pass at each step.
- A clean clone plus `dvc pull` (or re-download) reproduces manifest and cache hashes.
- `uv run python -m brainfm.eval.run experiment=smoke compute=laptop-mps` finishes in under 2 minutes and logs the items above.
- Unit tests on synthetic data: no patient in both train and test; the null model recovers a planted spatial effect; channel names match between EDF, `channels.tsv` and `electrodes.tsv`.
