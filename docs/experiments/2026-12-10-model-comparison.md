# 2026-12-10: Universal Brain Model on HUP onset-zone contacts
**Question:** does the frozen model localize onset-zone contacts better than the spatial nulls?
**Setup:** [ADR 0008](../decisions/0008-localization-protocol.md), [0011](../decisions/0011-baseline-analysis.md) and [0012](../decisions/0012-model-analysis.md), all committed before any model score. `uv run python -m brainfm.eval.run experiment=model` (896 s). 56 patients, 5-fold by patient, 3 repeats. Tables: [summary](../benchmarks/model-summary.csv), [per patient](../benchmarks/model-per-patient.csv), [repeats](../benchmarks/model-repeats.csv).

## Pre-specified tests (per-patient AUROC, paired patient bootstrap)
| Test | With model | Without | Difference (95% CI) | Passes |
|---|---|---|---|---|
| Primary: null_position+model vs null_position | 0.810 | 0.681 | +0.129 (0.079 to 0.178) | yes |
| Required: null_conrad+model vs null_conrad | 0.811 | 0.756 | +0.055 (0.016 to 0.097) | yes |
| Required: null_conrad+model vs null_conrad_l2 | 0.811 | 0.756 | +0.054 (0.015 to 0.095) | yes |
| Key secondary: null_position+spikes+model vs null_position+spikes | 0.816 | 0.759 | +0.057 (0.015 to 0.100) | yes |

## Read this before the table: the "combined" models are mostly the model alone
All inputs share one L2 penalty. The 768 embedding inputs have a total variance of 768; the 200 position inputs about 0.8, region and density about 1.5, spikes 1. The penalty therefore leaves the small blocks with little or no say:
- `model` and `null_position+model` differ by at most 0.003 AUROC in any patient (both 0.810); with region and density, at most 0.026.
- So each test above is in effect **model alone against the null**. That the model ranks contacts better than each null stands. Nothing here shows what the model adds **on top of** position, density or spikes, or whether they add to it. The key secondary is not a real test of that.
- This is a design flaw in the analysis, noticed after the scores. The results are reported as specified.

## Controls (exploratory)
| Model alone | AUROC | Trained model minus control (95% CI) |
|---|---|---|
| trained | 0.810 | |
| blanked positions | 0.778 | +0.032 (-0.007 to 0.070) |
| shuffled positions | 0.713 | +0.097 (0.059 to 0.134) |
| untrained (3 seeds) | 0.680 | +0.130 (0.079 to 0.180) |

- Pretraining matters: an untrained copy does no better than position alone (0.681).
- Most of the result survives blanking positions (0.778), so it comes largely from the signal. Wrong positions hurt more than none.

## Subgroups and time pooling (exploratory)
| null_conrad+model vs null_conrad | Difference (95% CI) |
|---|---|
| SEEG (36) | +0.085 (0.035 to 0.138) |
| ECoG (20) | +0.002 (-0.056 to 0.060) |
| first 5 minutes only | +0.052 (0.011 to 0.094) |
| mean plus standard deviation | +0.047 (0.005 to 0.092) |

- **The gain over the published null is in SEEG only.** On surface grids the model equals region plus density (0.75).
- Both time-pooling checks agree with the main result; adding the standard deviation does not help.
- Average precision: model 0.47, region plus density 0.41, spikes 0.40, position 0.30 (chance 0.11).

## Limits
- The public checkpoint may have seen these patients' recordings without labels ([model card](../models/universal-brain.md#pretraining-overlap-with-hup)).
- One hospital; no bipolar reference check yet; no artifact removal; one readout (linear, time-averaged).
- The required test's margin (+0.055) is close to the smallest gain detectable at 80% power (0.058).
