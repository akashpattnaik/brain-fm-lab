# Roadmap

Status as of 2026-12-11: the model beats spike rate only when trained on the same population with enough subjects (children 0.90 vs 0.86, adults 0.82 vs 0.75). Trained on adults, it loses to spike rate in children. The within-population results are exploratory.

## Steps
- [x] 0. Bootstrap (repo, uv workspace, docs, pre-commit)
- [x] 1. Docs rescope
- [x] 2. Spike detectors: Janca at 4.5 primary, AiED not run in this phase (rank correlation 0.44 vs 0.39, not distinguishable)
- [x] 3. Feasibility: UBM runs on 5 HUP patients on the laptop
- [x] 4. Data layer: HUP tables, split manifest, DVC, dataset and preprocess configs (ADR 0010)
- [x] 5. Baselines: spatial nulls, spikes, band power ([results](experiments/2026-12-10-baselines.md))
- [x] 6. UBM, controls, core comparison ([results](experiments/2026-12-10-model-comparison.md))
- [x] 7. Resected-contact labels ([results](experiments/2026-12-10-surgery-tests.md)), pediatric transfer ([results](experiments/2026-12-11-pediatric-external.md))

## Next steps
1. Publish the LinkedIn post (drafted).
2. Before the repository goes public: add a license, run a secret scanner.
3. DRE-LZSH as a smaller test on data not found in pretraining (needs its own ADR).
4. Also open: stacking, bipolar reference check, LoRA.

## Open questions
- Which studies did the public UBM checkpoint use (HUP? UCLA?)? Could be asked on the model's repository.
- Do HUP coordinates use fsaverage or ICBM152? (They are millimetres.)
- Free remote for DVC.
