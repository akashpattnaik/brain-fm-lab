# Roadmap

Status as of 2026-12-10: **rescoped to iEEG seizure localization** ([plan v3](project-plan.md)). No results yet.

## Steps
- [x] 0. Bootstrap (repo, uv workspace, docs, pre-commit)
- [x] 1. Docs rescope
- [x] 2. Spike detectors: Janca at 4.5 primary, AiED not run in this phase (rank correlation 0.44 vs 0.39, not distinguishable)
- [x] 3. Feasibility: UBM runs on 5 HUP patients on the laptop
- [x] 4. Data layer: HUP tables, split manifest, DVC, dataset and preprocess configs (ADR 0010)
- [ ] 5. Baselines: spatial nulls, spikes, band power
- [ ] 6. UBM, controls, core comparison
- [ ] 7. Resected-contact labels, pediatric transfer

## Next steps
1. Review and merge PR 8.
2. On the user's go-ahead: baselines (step 5), including Janca detections on all of HUP.
3. Undecided: add secondary pooling checks to ADR 0008 (first 5 minutes only; peaks or variability beside the mean). Decide before any HUP result.
4. Before using half-precision model outputs, compare them with full precision.

## Open questions
- Which studies did the public UBM checkpoint use (HUP? UCLA?)? Could be asked on the model's repository.
- Do HUP coordinates use fsaverage or ICBM152? (They are millimetres.)
- Which atlas gives the null model its region labels, and under what license?
- Free remote for DVC.
