# Roadmap

Status as of 2026-12-07: **Phase 0 (bootstrap) done** (repo scaffold, docs, private GitHub repo). Next: Phase 0.5 verification, then Phase 1.
Full detail: [project-plan.md](project-plan.md).

## Phases
- [x] 0. Bootstrap: git, private repo, uv workspace skeleton, docs, pre-commit config
- [ ] 0.5 Verify stale facts online (see "Open questions") and write first model/dataset cards
- [ ] 1. Data foundation: one small OpenNeuro EEG + one iEEG-BIDS dataset; `mne-bids` loading; BIDS validator; split manifests
- [ ] 2. Storage comparison: BIDS -> EDF/NWB/Zarr converters + benchmark harness (criteria in project-plan gap 7); ADR
- [ ] 3. Versioning: same dataset under DVC and DataLad; document friction; pick default
- [ ] 4. Hydra + W&B wiring; <2 min smoke experiment
- [ ] 5. Baselines (Braindecode, band-power + LR/XGBoost)
- [ ] 6. FM adapters (2-3 models), frozen-embedding extraction, linear probe, compare to paper numbers
- [ ] 7. iEEG extension (channel-handling strategy, seizure/state task)
- [ ] 8. Write-up

## Next steps (start of the next session)
1. `uv sync` and confirm `uv run pytest` / pre-commit work; fix scaffold issues (packages are empty stubs).
2. Phase 0.5: research current EEG/iEEG foundation models (HF/GitHub), their licenses and weights; pick 2-3 for v1.
3. Pick benchmark tasks that are downloadable without a DUA; choose the first OpenNeuro EEG and iEEG datasets.
4. Write ADR 0003 (v1 scope: models x tasks) and datasets/models cards.

## Open questions
- Which 2-3 foundation models for v1? (candidates to verify: LaBraM, CBraMod, BIOT, EEGPT, REVE, LUNA; iEEG: BrainBERT/PopT-style)
- Which benchmark datasets are open without DUA? (TUH corpora, SEED and Brain Treebank need access requests)
- Free remote for DVC (HF Hub? Google Drive?) and DataLad (OpenNeuro mirrors / GitHub for git part)
- Is iEEG in v1 scope or phase 7 only? (current plan: phase 7)
- How to handle per-package Hydra config groups (SearchPathPlugin vs `pkg://`)?
