# 2026-12-11: External test on pediatric ds005398

**Setup:** [ADR 0016](../decisions/0016-external-test.md). Classifiers trained and frozen on HUP, scored once on a second dataset (Detroit and UCLA children, grid electrodes). Amendments (first 10 minutes only; blank windows dropped) were made before any score was seen. `uv run python scripts/score_pediatric.py experiment=headtohead`. Tables: [summary](../benchmarks/pediatric-summary.csv), [per-subject channel test](../benchmarks/pediatric-channel-per-subject.csv).

## Channel test: onset contacts against contacts left in place (100 seizure-free subjects)
| Method | AUROC | Average precision | Model minus method, AUROC (95% CI) |
|---|---|---|---|
| Spike rate | 0.861 | 0.625 | -0.117 (-0.166 to -0.069) |
| Spikes + band power | 0.810 | 0.517 | -0.065 (-0.103 to -0.028) |
| Combined baseline | 0.767 | 0.500 | -0.022 (-0.057 to 0.012) |
| Universal Brain Model, positions blanked | 0.763 | 0.490 | -0.019 (-0.054 to 0.019) |
| Universal Brain Model | 0.745 | 0.432 | |
| Spatial null | 0.629 | 0.325 | +0.115 (0.062 to 0.171) |

- **The main test, fixed in advance in the repository (not registered externally), succeeded:** the model beats the spatial null, +0.115 (0.062 to 0.171). It holds in both hospitals: Detroit +0.103 (85 subjects), UCLA +0.184 (15).
- **Spike rate alone is clearly better than the model**, and so are spikes plus band power. On HUP the order was the reverse.
- Blanking electrode positions does not hurt the model here (average precision is higher without them).

## Checks added after scoring (exploratory; not part of the plan)
| Check | Model minus spatial null, AUROC |
|---|---|
| As reported | +0.115 |
| Pediatric positions (MNI152) converted to the atlas's space (MNI305), median shift 2.3 mm | +0.125 |
| Without the three blank-window subjects | +0.114 |
| Without six UCLA subjects whose contacts sit a median over 5 mm from grey matter | +0.110 |
| Against the position-matched null instead (0.554 here), which this test's plan left out | +0.190 |

The pediatric positions were used as if they were in the atlas's space. Not tested: the untrained model, bipolar reference or a second spike detector on this cohort.

## Outcome test (exploratory): 110 seizure-free against 49 not
AUC for seizure freedom: spatial null 0.64 (0.55 to 0.73), combined baseline 0.61 (0.51 to 0.70), spike rate 0.59 (0.50 to 0.69), model 0.58 (0.48 to 0.67), clinicians' onset zone 0.55 (0.44 to 0.65). The model is not clearly different from any method or reference. No correction for the many comparisons.

## Limits
- The model probably saw these recordings in pretraining (self-supervised, no clinical labels). NeuralBench's onset-zone task includes this dataset.
- Children, grid electrodes, short sleep recordings, two hospitals. No clinical context beyond signal and position.
- Why spike rate does so well here and not on HUP is not known; it was not tested.
- Three Detroit recordings were mostly blank. Their 156 neighbours were not rechecked for blank stretches shorter than 8 s.
