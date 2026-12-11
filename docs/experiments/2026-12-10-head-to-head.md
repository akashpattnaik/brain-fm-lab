# 2026-12-10: Foundation model against conventional markers (exploratory)
**Question:** are the model's embeddings a better onset-zone marker than spikes, location or other conventional features?
**Setup:** [ADR 0013](../decisions/0013-head-to-head.md), written after the model scores were seen and before the combined baseline was run. `uv run python -m brainfm.eval.run experiment=headtohead`. 56 patients, 5-fold by patient, 3 repeats. Tables: [summary](../benchmarks/headtohead-summary.csv), [per patient](../benchmarks/headtohead-per-patient.csv), [repeats](../benchmarks/headtohead-repeats.csv).

| Marker | AUROC | Average precision | Model minus marker, AUROC (95% CI) |
|---|---|---|---|
| Foundation model | 0.810 | 0.467 | |
| All conventional combined | 0.826 | 0.481 | -0.016 (-0.048 to 0.013) |
| Region + density | 0.756 | 0.409 | +0.054 (0.014 to 0.096) |
| Spikes | 0.740 | 0.397 | +0.070 (0.019 to 0.119) |
| Band power | 0.724 | 0.343 | +0.086 (0.035 to 0.137) |
| Position | 0.681 | 0.298 | +0.129 (0.079 to 0.178) |

- **The model beats each conventional marker on its own, and does not beat them combined.** The combination is region, density, spike rate and six band powers (11 inputs). The smallest difference detectable at 80% power here is about 0.045.
- The first-5-minutes check agrees (model minus combined -0.014, -0.048 to 0.017).

## By implant
| Model minus | SEEG (36) | ECoG (20) |
|---|---|---|
| combined | -0.027 (-0.071 to 0.011) | +0.003 (-0.044 to 0.047) |
| region + density | +0.084 (0.032 to 0.138) | +0.001 (-0.058 to 0.060) |
| spikes | +0.047 (-0.017 to 0.108) | +0.111 (0.028 to 0.185) |
| band power | +0.090 (0.026 to 0.156) | +0.078 (-0.010 to 0.156) |

## Not tested
Whether the model **adds** to the conventional features (stacking) is left for later. A tie on average does not say the two find the same contacts.

## Limits
Those of the [model comparison](2026-12-10-model-comparison.md). The spike marker rests on short recordings (median 10 minutes per patient).
