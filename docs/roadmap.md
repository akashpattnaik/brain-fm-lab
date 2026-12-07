# Roadmap

Status as of 2026-12-07: **Phase 0 nearly done.** Environment verified; ADR 0005 and 0006 are proposed and need approval.
Full detail: [project-plan.md](project-plan.md).

## Phases
- [ ] 0. Bootstrap + research
  - [x] git, private repo, uv workspace skeleton, docs, pre-commit config
  - [x] `uv sync`, `uv run pytest`, pre-commit clean
  - [x] Research FMs and harnesses; [ADR 0005](decisions/0005-harness-models-tasks.md) drafted
  - [x] [ADR 0006](decisions/0006-versioning-tool.md) drafted
  - [ ] Approve ADR 0005 and 0006
- [ ] 1. Vertical slice: baselines on task 1 (includes Hydra + W&B smoke run)
- [ ] 2. Vertical slice: first FM on task 1
- [ ] 3. Full v1 grid (2 FMs x 2 tasks)
- [ ] 4. Versioning hardening
- [ ] 5. Storage study
- [ ] 6. Write-up

## Next steps
1. Approve or amend ADR 0005 and 0006.
2. Add `neuralbench` to `packages/eval`; run `neuralbench eeg sleep_stage --debug` to see whether it works on MPS.
3. Download Sleep-EDF, export the split manifest to `splits/`, run EEGNet and the feature + LR baseline.

## Open questions
- Free remote for DVC.
- Can the harness's `cospectra_log_lr` serve as the band-power baseline?
- Does CHB-MIT seed spread allow a ±2 point tolerance?
- CHB-MIT cache size: estimated ~50 GB per preprocessing config as float32 (NeuralBench memmap cache). Try `store_dtype=float16` or run on cloud; measure first.
- iEEG-readiness (v2): adapters should accept channel types and positions as well as names; flatten pooling assumes a fixed channel count, so iEEG needs mean or attention pooling.
