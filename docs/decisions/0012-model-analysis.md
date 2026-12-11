# 0012: Model analysis choices
Status: accepted (2026-12-10, user merged PR 12), **written before any model score against onset-zone labels**

**Context:** [0008](0008-localization-protocol.md) names the model comparisons and controls but not how they are built.

## Embeddings
- `facebook/universal-brain-base`, revision `dacd78fe5461a94a094c3fbba84858eff74de3a7`, frozen. Common average reference, 8 s windows, all contacts at once. The 16 patch tokens of a window are averaged: one 768-d vector per contact per window, stored in half precision.
- Pooled over windows per [0008](0008-localization-protocol.md), then z-scored within patient ([0011](0011-baseline-analysis.md)). Mean-plus-standard-deviation is z-scored the same way.

## Controls
| Variant | What changes |
|---|---|
| `untrained` | same architecture, random weights, seeds 0, 1, 2; split repeat r uses seed r |
| `blank_position` | the three coordinates given to the model are zero, its own value for unknown |
| `shuffled_position` | coordinates permuted among a patient's contacts, the same permutation in all their recordings |

Electrode type is still given. Controls are reported alone (`model@...`) and added to position (`null_position+model@...`), with the paired difference from the trained model. Only the classifier's own position terms use the true coordinates.

## Classifier
As in 0011, with one change: the penalty grid gains 1e-5 and 1e-4, because 768 or more inputs may need a stronger penalty. Comparators are refitted in the same run with the same grid, so both sides of every comparison share it. `null_conrad` stays unpenalized.

## Tests, in order
1. Primary: `null_position+model` - `null_position`.
2. Required with it: `null_conrad+model` - `null_conrad` and - `null_conrad_l2`.
3. Key secondary: `null_position+spikes+model` - `null_position+spikes`.

All else is exploratory, including every control.

**Consequences:** About 4 GB of embeddings. Changing this after model scores are seen needs a new ADR that says so.

## Amendment, 2026-12-10: three limits, written before any model score
A first run was started and stopped after four baseline models had finished; no model score was computed or seen.
- **Bipolar reference:** [0008](0008-localization-protocol.md) said this sensitivity check would be built before the core comparison. It was not. It will follow as a secondary check and cannot replace the result under the common average reference.
- **Artifacts:** no artifact removal was applied. Every method uses the same data.
- **Readout:** the model is tested through time-averaged embeddings and logistic regression. A negative result says this readout adds nothing, not that the model cannot. Any other readout tried afterwards is exploratory.
