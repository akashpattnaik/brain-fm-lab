# 2026-12-10: Baselines on HUP onset-zone contacts
**Question:** how well do position, spike rate and band power rank onset-zone contacts, before any foundation model?
**Setup:** [ADR 0011](../decisions/0011-baseline-analysis.md), committed before scoring. `uv run python -m brainfm.eval.run experiment=baselines`. 56 patients, 5-fold by patient repeated 3 times ([ADR 0008](../decisions/0008-localization-protocol.md), amendment). Tables: [per patient](../benchmarks/baselines-per-patient.csv), [summary](../benchmarks/baselines-summary.csv).

Current numbers: 5-fold by patient, 3 repeats. The run takes about 2 minutes (leave-one-patient-out took over 20).

| Model | AUROC, all (95% CI) | SEEG (36) | ECoG (20) | Average precision |
|---|---|---|---|---|
| null_position+spikes | **0.759** (0.71-0.81) | 0.81 | 0.67 | 0.42 |
| null_conrad (region + density) | 0.756 (0.70-0.81) | 0.76 | 0.75 | 0.41 |
| null_conrad_l2 (penalized) | 0.756 (0.71-0.81) | 0.76 | 0.75 | 0.41 |
| spikes | 0.740 (0.69-0.79) | 0.80 | 0.64 | 0.40 |
| null_position+bandpower | 0.739 (0.69-0.79) | 0.77 | 0.69 | 0.38 |
| bandpower | 0.724 (0.67-0.77) | 0.75 | 0.67 | 0.34 |
| null_position (primary comparator) | 0.681 (0.62-0.74) | 0.69 | 0.66 | 0.30 |

Chance: AUROC 0.5, average precision 0.11. `spikes` equals the raw ranking by spike rate.

| Paired difference in AUROC | Mean (95% CI) |
|---|---|
| null_position+spikes - null_position | +0.078 (0.036 to 0.124) |
| null_position+bandpower - null_position | +0.058 (0.014 to 0.101) |
| null_position - null_conrad | -0.075 (-0.117 to -0.031) |
| null_conrad_l2 - null_conrad | +0.001 (-0.001 to 0.002) |

- **The primary comparator is the weaker null.** Position (x, y, z) scores below region plus density, so passing the primary test would not show that a model beats the published spatial null. A likely reason, not tested: electrode density reflects where clinicians suspected onset. The model reads all of a patient's contact positions at once, so it could pick this up too.
- **Protocol changes that followed:** the model must now beat this null too, both as published and penalized ([ADR 0008](../decisions/0008-localization-protocol.md), amendments).
- **Repeats matter for position alone:** its cohort mean ranges from 0.675 to 0.691 over the 3 repeats ([ranges](../benchmarks/baselines-repeats.csv)).
- **Spikes** add to position in SEEG (+0.11) and not clearly in ECoG (+0.02). Exploratory.
- **First 5 minutes only:** same conclusions; spikes fall from 0.740 to 0.724.
- **Spike-rate stability** between a patient's first two recordings: median Spearman 0.67.
- **Smallest detectable gain** (80% power): about 0.06 AUROC.
- These are single-cohort results on short recordings, with one spike detector.

**Earlier schemes** (leave-one-patient-out, all recordings, after code review): position+spikes 0.767, region+density 0.757, spikes 0.740, position+band power 0.736, band power 0.720, position 0.692. One conclusion changed with the scheme: band power's gain over position was +0.044 (CI -0.003 to 0.090) and is now +0.058 (0.014 to 0.101).
