# 0013: Head-to-head comparison with a combined conventional baseline
Status: accepted (2026-12-10), **exploratory: written after the model scores were seen**, before the combined baseline was run

**Context:** The question of interest is whether the model's embeddings mark the onset zone better than conventional markers. The pre-specified tests ([0012](0012-model-analysis.md)) used "null + model", which turned out to be the model alone.
**Options:** head-to-head only; add a combined conventional baseline; stack the model with the conventional features.
**Decision**
- `model` alone against `null_conrad`, `null_position`, `spikes` and `bandpower`, each as a paired per-patient AUROC difference.
- `conventional`: region, electrode density, spike rate and six band powers (11 inputs) in one L2 logistic regression with the same folds and penalty grid. Position encoding is left out, since its 200 inputs would swamp the others as the embeddings did.
- Same experiment run for all, with all recordings and the first 5 minutes.
- Stacking (does the model add to the conventional features?) is left for later.

**Consequences:** None of this is confirmatory. The pre-specified results stay as reported.
