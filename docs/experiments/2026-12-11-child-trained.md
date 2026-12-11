# 2026-12-11: Why spike rate beat the model on pediatric data (exploratory)
**Setup:** [ADR 0018](../decisions/0018-child-trained.md), committed before any child-trained score. `uv run python scripts/child_trained.py experiment=headtohead`. Tables: [summary](../benchmarks/child-trained-summary.csv), [per subject](../benchmarks/child-trained-per-subject.csv), [model against spikes](../benchmarks/model-vs-spikes.csv).

## Fitted on children, scored on other children (100 subjects, AUROC)
| Method | Fitted on adults | Fitted on children |
|---|---|---|
| Model's score and spike rate | | 0.914 |
| Universal Brain Model | 0.745 | 0.901 |
| Combined baseline | 0.767 | 0.864 |
| Spike rate | 0.861 | 0.861 |
| Spikes + band power | 0.810 | 0.854 |
| Model, positions blanked | 0.763 | 0.846 |
| Spatial null | 0.629 | 0.662 |

- Fitted on children, **the model is above spike rate: +0.040 (0.008 to 0.071)**. With spike rate added: +0.053 (0.033 to 0.074).
- By the rule fixed in advance, fitting on adults largely explains the gap.
- Here, unlike the adult-fitted comparison, blanking positions costs the model.

**What this does not separate:** the child-fitted classifiers also train on more people (about 127 per fold against 56), at the same two hospitals, in the same sleep state. Age, training size and recording setting are confounded.

## Where the model beats spike rate (descriptive, uncorrected)
- **Adults (HUP):** the model's mean is above spike rate's in every third of four factors. Recording minutes cannot be analysed: 55 of 56 adults have exactly 10.
- **Children (adult-fitted model):** the difference grows with age (Spearman 0.31). Youngest third (median 7 years): model 0.72, spikes 0.92. Oldest (17 years): model 0.79, spikes 0.79. Spike rate level, onset share, contact count and recording length matter little.

Corrected 2026-12-11 after a code review: tied values had been split between thirds, which produced a spurious adult result for recording minutes and shifted the age thirds.

## Limits
Exploratory, on data already scored. The model probably saw these recordings in pretraining. No position-matched null was fitted on children, so how much of the model's gain is location is not known.
