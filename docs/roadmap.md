# Roadmap

Status as of 2026-12-10: **rescoped to iEEG seizure localization** ([plan v3](project-plan.md)). No results yet.

## Steps
- [x] 0. Bootstrap (repo, uv workspace, docs, pre-commit)
- [x] 1. Docs rescope
- [ ] 2. Spike detectors, scored on Falach
- [ ] 3. Feasibility: UBM on 5 HUP patients
- [ ] 4. Data layer
- [ ] 5. Baselines: spatial nulls, spikes, band power
- [ ] 6. UBM, controls, core comparison
- [ ] 7. Resected-contact labels, pediatric transfer

## Next steps
1. Merge PRs 1 to 4 in order.
2. Build the spike detectors (ADR 0009).
3. Run the feasibility check.

## Open questions
- Which studies did the public UBM checkpoint use? Are the UCLA patients in them?
- Do HUP coordinates use fsaverage or ICBM152, and metres or millimetres?
- Which atlas gives the null model its region labels, and under what license?
- Free remote for DVC.
