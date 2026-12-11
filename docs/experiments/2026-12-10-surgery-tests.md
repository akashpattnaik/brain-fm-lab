# 2026-12-10: Channel and outcome tests against surgery results (exploratory)
**Setup:** [ADR 0015](../decisions/0015-resection-tests.md), committed before any score was compared with resection or outcome labels. `uv run python scripts/surgery_tests.py experiment=headtohead`. Tables: [summary](../benchmarks/surgery-summary.csv), [per-subject channel test](../benchmarks/surgery-channel-per-subject.csv).

## Channel test: onset contacts against contacts left in place (36 seizure-free subjects)
| Method | AUROC | Average precision | Model minus method, AUROC (95% CI) | Model minus method, average precision (95% CI) |
|---|---|---|---|---|
| Combined baseline | 0.839 | 0.537 | -0.014 (-0.052 to 0.020) | +0.004 (-0.056 to 0.061) |
| Foundation model | 0.825 | 0.541 | | |
| Spatial null | 0.776 | 0.488 | +0.049 (-0.012 to 0.111) | +0.053 (-0.035 to 0.141) |
| Spikes + band power | 0.762 | 0.446 | +0.063 (0.009 to 0.119) | +0.095 (0.027 to 0.169) |
| Spike rate | 0.749 | 0.437 | +0.076 (0.032 to 0.122) | +0.104 (0.013 to 0.198) |

- The model is clearly ahead of spike rate and of spikes plus band power on both metrics, level with the combined baseline, and not clearly ahead of the spatial null.
- Without the four seizure-free subjects who had no onset contact removed (32), every AUROC rises slightly and the same differences are clear.
- Pooled AUC for spike rate (0.44) is not meaningful: its probabilities hardly vary within a subject and their level differs between folds.

## Outcome test: does the resected share of a method's score predict seizure freedom? (36 against 20)
| Resected share of | AUC (95% CI) | Rank-based check |
|---|---|---|
| Foundation model | 0.53 (0.37 to 0.68) | 0.49 |
| Combined baseline | 0.51 (0.35 to 0.67) | 0.47 |
| Spikes + band power | 0.54 (0.38 to 0.70) | 0.49 |
| Spatial null | 0.57 (0.41 to 0.72) | 0.55 |
| Spike rate | not valid (see below) | 0.46 |
| Clinicians' onset zone (reference) | 0.55 (0.39 to 0.70) | |
| Share of contacts removed, no scores (reference) | 0.61 (0.44 to 0.75) | |

- **Nothing predicts outcome**, including the clinicians' own onset zone. No method is above 0.5 or above the no-score reference. The test cannot tell the methods apart here.
- **Design flaw, found after running:** the resection ratio depends on the probability scale, which the penalty strength sets and AUROC ignores. The spike classifier's probabilities are nearly flat (largest over smallest 1.01 within a subject), so its ratio equals the share of contacts removed. Only the rank-based check is usable for spikes.

## Limits
**Very little data and no clinical context (applies to every HUP result here):** each subject contributes short interictal clips (median about 10 minutes, range 5 to 40) from one centre, 56 subjects in all. The methods see only that signal and electrode position: no seizure recordings, MRI findings, semiology or other work-up that clinicians used to mark the onset zone. These results say nothing about performance in clinical decision-making.

Exploratory; many comparisons, none corrected. Resection labels look incomplete ([label check](../decisions/0015-resection-tests.md)). The model may have seen these recordings in pretraining. The classifiers were trained on onset labels.
