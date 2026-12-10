# Roadmap

Status as of 2026-12-10: **rescoped to iEEG seizure localization** ([plan v3](project-plan.md)). No results yet.

## Steps
- [x] 0. Bootstrap (repo, uv workspace, docs, pre-commit)
- [x] 1. Docs rescope
- [x] 2. Spike detectors: Janca at 4.5 primary, AiED alongside (rank correlation 0.44 vs 0.39, not distinguishable)
- [ ] 3. Feasibility: UBM on 5 HUP patients
- [ ] 4. Data layer
- [ ] 5. Baselines: spatial nulls, spikes, band power
- [ ] 6. UBM, controls, core comparison
- [ ] 7. Resected-contact labels, pediatric transfer

## Next steps
1. Review and merge PR 6.
2. On the user's go-ahead: feasibility check (UBM on 5 HUP patients).

## Open questions
- Which studies did the public UBM checkpoint use? Are the UCLA patients in them?
- Do HUP coordinates use fsaverage or ICBM152, and metres or millimetres?
- Which atlas gives the null model its region labels, and under what license?
- Free remote for DVC.
- Why does the AiED port differ from the published sample output?
