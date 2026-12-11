# Roadmap

Status as of 2026-12-10: **rescoped to iEEG seizure localization** ([plan v3](project-plan.md)). No results yet.

## Steps
- [x] 0. Bootstrap (repo, uv workspace, docs, pre-commit)
- [x] 1. Docs rescope
- [x] 2. Spike detectors: Janca at 4.5 primary, AiED not run in this phase (rank correlation 0.44 vs 0.39, not distinguishable)
- [x] 3. Feasibility: UBM runs on 5 HUP patients on the laptop
- [x] 4. Data layer: HUP tables, split manifest, DVC, dataset and preprocess configs (ADR 0010)
- [x] 5. Baselines: spatial nulls, spikes, band power ([results](experiments/2026-12-10-baselines.md))
- [ ] 6. UBM, controls, core comparison
- [ ] 7. Resected-contact labels, pediatric transfer

## Next steps
1. Review PR 12, including the choices in ADR 0012 (proposed). **No model score exists yet.**
2. After merge and go-ahead: `uv run python -m brainfm.eval.run experiment=model` (about 30 minutes, estimated from timing on scrambled labels), then write up the results.

## Open questions
- Which studies did the public UBM checkpoint use (HUP? UCLA?)? Could be asked on the model's repository.
- Do HUP coordinates use fsaverage or ICBM152? (They are millimetres.)
- Free remote for DVC.
