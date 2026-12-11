# 2026-12-10: Baselines on HUP onset-zone contacts
**Question:** how well do position, spike rate and band power rank onset-zone contacts, before any foundation model?
**Setup:** [ADR 0011](../decisions/0011-baseline-analysis.md), committed before scoring. `uv run python -m brainfm.eval.run experiment=baselines`. 56 patients, leave-one-patient-out. Tables: [per patient](../benchmarks/baselines-per-patient.csv), [summary](../benchmarks/baselines-summary.csv).

Numbers are from the run after code review (equal time windows, three seeds, penalized Conrad baseline).

| Model | AUROC, all (95% CI) | SEEG (36) | ECoG (20) | Average precision |
|---|---|---|---|---|
| null_position+spikes | **0.767** (0.71-0.82) | 0.82 | 0.68 | 0.42 |
| null_conrad_l2 (penalized) | 0.758 (0.71-0.81) | 0.76 | 0.75 | 0.41 |
| null_conrad (region + density) | 0.757 (0.71-0.81) | 0.76 | 0.75 | 0.41 |
| spikes | 0.740 (0.69-0.79) | 0.80 | 0.64 | 0.40 |
| null_position+bandpower | 0.736 (0.68-0.78) | 0.77 | 0.68 | 0.38 |
| bandpower | 0.720 (0.67-0.77) | 0.75 | 0.66 | 0.35 |
| null_position (primary comparator) | 0.692 (0.64-0.75) | 0.71 | 0.67 | 0.29 |

Chance: AUROC 0.5, average precision 0.11. `spikes` equals the raw ranking by spike rate.

| Paired difference in AUROC | Mean (95% CI) |
|---|---|
| null_position+spikes - null_position | +0.076 (0.028 to 0.128) |
| null_position+bandpower - null_position | +0.044 (-0.003 to 0.090) |
| null_position - null_conrad | -0.066 (-0.107 to -0.023) |
| null_conrad_l2 - null_conrad | 0.000 (-0.004 to 0.004) |

- **The primary comparator is the weaker null.** Position (x, y, z) scores below region plus density, so passing the primary test would not show that a model beats the published spatial null. A likely reason, not tested: electrode density reflects where clinicians suspected onset. The model reads all of a patient's contact positions at once, so it could pick this up too.
- **Protocol changes that followed:** the model must now beat this null too, both as published and penalized ([ADR 0008](../decisions/0008-localization-protocol.md), amendments).
- **Seeds matter for position alone:** its cohort mean ranges from 0.676 to 0.700 over seeds 0-2 ([seeds](../benchmarks/baselines-seeds.csv)); combinations vary by 0.005.
- **Spikes** add to position in SEEG (+0.11) and not clearly in ECoG (+0.02, CI -0.05 to 0.08). Exploratory.
- **First 5 minutes only:** same conclusions; spikes fall from 0.740 to 0.724.
- **Spike-rate stability** between a patient's first two recordings: median Spearman 0.67.
- **Smallest detectable gain** (80% power): about 0.07 AUROC.
- These are single-cohort results on short recordings, with one spike detector.

**First run, before the review fixes** (all recordings): position+spikes 0.765, region+density 0.757, spikes 0.740, position+band power 0.737, band power 0.720, position 0.698.
