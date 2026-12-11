# 0018: Why does spike rate beat the model on the pediatric data?
**Status:** accepted, 2026-12-11 (approved by the user). Exploratory: the pediatric scores from [ADR 0016](0016-external-test.md) had been seen. No child-trained score existed when this was written.

**Question 1: is it because the classifiers learned on adults?**
- Fit the same methods on pediatric subjects instead: `model`, `model@blank_position`, `spikes`, `signal`, `conventional`, `null_conrad`, and the model's score with spike rate in one small classifier.
- 5-fold by subject, 3 repeats, each fold mixed by site. Training uses every contact with a known onset label from all 159 subjects outside the fold. Penalty chosen inside the training folds.
- Scored with the same channel test (100 seizure-free subjects, onset against preserved contacts), per subject, averaged over repeats.
- **Reading:** if the child-trained model is still below child-trained spike rate with a paired 95% interval below zero, adult training does not explain the gap. If the interval includes zero or lies above it, it largely does.
- Also reported: child-trained minus adult-trained for each method, and model plus spike rate minus spike rate.

**Question 2: for which subjects does the model do better than spike rate?**
- Per subject, model minus spike-rate AUROC, against five things fixed here: mean spikes per contact per minute, share of contacts in the onset zone, number of contacts, age, recording minutes.
- Spearman correlation, and mean AUROCs in thirds of each. HUP (56, cross-validated, all contacts) and pediatric (100, adult-trained, channel test) separately.
- Descriptive only; ten correlations, none corrected.

**Limits:** the pediatric set is now used for both fitting and looking, so nothing here confirms anything. The model probably saw these recordings in pretraining.
