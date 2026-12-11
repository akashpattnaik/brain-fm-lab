# 0015: Channel and outcome tests against surgery results
Status: proposed (2026-12-10), **exploratory** (HUP onset-zone scores have been seen); written before any score was compared with resection or outcome labels

**Context:** All results so far use onset-zone labels. The Omni-iEEG benchmark ([arXiv 2602.16072](https://arxiv.org/abs/2602.16072), Sec. 4.2.2) adds two tests tied to surgery. We take its definitions, not its data (no declared licence).

**Options:** resected-contact labels only; the paper's two tests; both.

**Decision:** the paper's two tests, on HUP, using the saved out-of-fold scores of the onset-zone classifiers. Nothing is retrained.

**Methods:** `model`, `conventional`, spikes + band power, `null_conrad`, `spikes`.

**Channel test**
- Positives: onset-zone contacts. Negatives: contacts left in place in seizure-free subjects (Engel I). Resected contacts outside the onset zone are dropped.
- The paper does not say whether AUC is pooled or per subject, or whether positives come from subjects who were not seizure-free. **Ours:** mean per-subject AUROC and average precision over the 36 seizure-free subjects (all usable). Pooled AUC is secondary.

**Outcome test**
- Resection ratio = sum of a subject's scores on resected contacts / sum on all contacts.
- AUC of that ratio for seizure freedom (36 seizure-free, 20 not).
- The paper does not say what scale the scores are on. **Ours:** the classifier's predicted probability, averaged over the three repeats. Sensitivity check: share of the top-ranked contacts that were resected, taking as many as the subject has onset contacts.
- **Required references,** since removing more tissue can help by itself: the fraction of contacts resected (no scores), and the same ratio for the clinicians' onset zone.

**Comparisons:** paired differences from `model`, with 95% bootstrap intervals over subjects. A method counts as informative about outcome only if its AUC interval is above 0.5 **and** it is higher than the resected-fraction reference.

**Known limits, before running**
- The outcome test is small: only an AUC of about 0.73 or higher is likely to be detected (rough estimate). Differences between methods will be harder still.
- In seizure-free subjects, 160 of 332 onset-zone contacts are marked as not resected. Either the labels are imprecise (ablation volumes especially; 27 of 56 subjects had ablation) or not all onset contacts needed removing. Check this before trusting either test.
- The classifiers were trained on onset-zone labels, which the channel test's positives share. Only the outcome label is independent.
- The model may have seen these recordings in pretraining.

**Consequences:** Results are exploratory on HUP. A confirmatory version would apply the frozen classifiers to an external cohort.

## Amendment, 2026-12-10: label check (written before any score was compared with resection or outcome labels)
- `resect` is read correctly from `status_description`, and no subject's recordings disagree.
- The gap is in the published labels. Median share of onset contacts marked resected: 0.75 (seizure-free, ablation), 0.47 (seizure-free, resection); higher in SEEG than ECoG. The dataset does not say how overlap was determined.
- Four seizure-free subjects have no onset contact marked resected (HUP064, HUP087, HUP117, HUP150).
- **Decision:** use the labels as published. Add a sensitivity check without those four subjects, for both tests.
- "Higher than the resected-fraction reference" means the paired difference's 95% interval is above zero.

## Amendment, 2026-12-10: how HUP resection labels were made (after scoring)
- The amendment above said the dataset does not say how overlap was determined. That was wrong: its README says the resection/ablation zone was determined by segmenting the resection cavity. Why many onset contacts fall outside it is still unknown. No result changes.
