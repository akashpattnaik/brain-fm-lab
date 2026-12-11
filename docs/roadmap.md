# Roadmap

Status as of 2026-12-10: core comparison run on HUP. The model beats each conventional marker alone, **not** all of them combined (exploratory).

## Steps
- [x] 0. Bootstrap (repo, uv workspace, docs, pre-commit)
- [x] 1. Docs rescope
- [x] 2. Spike detectors: Janca at 4.5 primary, AiED not run in this phase (rank correlation 0.44 vs 0.39, not distinguishable)
- [x] 3. Feasibility: UBM runs on 5 HUP patients on the laptop
- [x] 4. Data layer: HUP tables, split manifest, DVC, dataset and preprocess configs (ADR 0010)
- [x] 5. Baselines: spatial nulls, spikes, band power ([results](experiments/2026-12-10-baselines.md))
- [x] 6. UBM, controls, core comparison ([results](experiments/2026-12-10-model-comparison.md))
- [ ] 7. Resected-contact labels, pediatric transfer

## Next steps
1. External test on pediatric ds005398 (ADR 0016): agree the plan, freeze the HUP classifiers and add their checksums, merge, then stream and score.
2. Then DRE-LZSH as a smaller test on data not found in pretraining (needs its own ADR).
3. LinkedIn post from the HUP results.
4. Also open: stacking, bipolar reference check, LoRA.

## Open questions
- Which studies did the public UBM checkpoint use (HUP? UCLA?)? Could be asked on the model's repository.
- Do HUP coordinates use fsaverage or ICBM152? (They are millimetres.)
- Free remote for DVC.
