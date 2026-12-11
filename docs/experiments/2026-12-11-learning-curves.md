# 2026-12-11: What it takes for the model to beat spike counting (exploratory)
**Setup:** [ADR 0019](../decisions/0019-learning-curves.md), committed before the run. `uv run python scripts/learning_curve.py experiment=headtohead`. Tables: [summary](../benchmarks/learning-curve-summary.csv) (size 0 means all), [per subject](../benchmarks/learning-curve-per-subject.csv).

## AUROC by number of training subjects
| Trained on, scored on | Method | 10 | 20 | 56 | All |
|---|---|---|---|---|---|
| Children, other children | Model | 0.804 | 0.847 | 0.887 | 0.898 (about 127) |
| | Combined baseline | 0.826 | 0.834 | 0.860 | 0.864 |
| | Position-matched null | 0.606 | 0.605 | 0.662 | 0.676 |
| | Spike rate (no training) | 0.861 | | | |
| Adults, the same children | Model | 0.681 | 0.696 | 0.745 (all) | |
| | Combined baseline | 0.763 | 0.798 | 0.767 (all) | |
| Adults, other adults | Model | 0.742 | 0.772 | 0.806 (all, about 45) | |
| | Combined baseline | 0.795 | 0.813 | 0.825 | |
| | Spike rate (no training) | 0.740 | | | |

## The three questions, by the rules fixed in advance
1. **Smallest size at which the model beats spike rate** (interval above zero): children on children, only with all (about 127): +0.037 (0.005 to 0.068); at 56 it is +0.026 (-0.005 to 0.057). Adults on adults, only with all (about 45): +0.066 (0.015 to 0.115). Adults on children, never: -0.117 with all 56.
2. **Who it learned from matters:** at 56, children-trained minus adult-trained on children is +0.142 (0.101 to 0.185).
3. **More than location:** model minus position-matched null, both fitted on children, +0.222 (0.172 to 0.273).

## Also seen (not tested)
With 10 or 20 training subjects the combined baseline's mean is above the model's, except for children at 20. The model was not the better choice when labels were scarce.

## Limits
Exploratory, on data already scored. Intervals cover which subjects are scored, not which are trained on (five draws). Adults and children differ in age, hospital and sleep state together. The model probably saw these recordings in pretraining.
