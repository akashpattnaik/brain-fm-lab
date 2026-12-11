# 0017: Pooling the model's 0.5 s tokens
**Status:** accepted, 2026-12-11 (approved by the user), when no token-level value had been computed.

**Question:** does keeping brief moments, instead of averaging over time, localize onset contacts better?

**Context:** the model gives one 768-d token per contact per 0.5 s. We average all of them, which may wash out brief events (untested). HUP and the pediatric set have both been scored, so nothing found here is a confirmation.

**Data:** HUP only, same 56 subjects, contacts, labels and splits. Pediatric is left out for now (too large). **DRE-LZSH is held out:** only its tables have been read; no signal is downloaded or scored until a method is fixed, and that test gets its own ADR.

**Candidates** (each is concatenated with the plain mean, except `mean` and `token_score`)

| Name | Per contact | Uses the spike detector |
|---|---|---|
| `mean` | average of all tokens (current, the baseline) | no |
| `upper` | each feature's 95th percentile over tokens | no |
| `rare` | average of its 5% of tokens furthest from the subject's typical token (mean over all contacts and times) | no |
| `token_score` | the classifier fitted on training subjects' means, applied to every token; 95th percentile of the scores | no |
| `event_locked` | average of tokens at times when any contact has a spike: the same times for every contact | yes, for times only |

Percentiles and fixed shares are used instead of the maximum, so recording length matters less.

**Evaluation:** logistic regression, penalty chosen inside the training folds, 5-fold by subject, 3 repeats; mean per-subject AUROC and average precision.
- The best candidate counts as an improvement only if it beats `mean` with a paired bootstrap 95% interval above zero. Picking the best of four inflates this, so it only earns a test on DRE-LZSH.
- Also reported: each against spike rate and the combined baseline, by implant type.
- Separately: `mean` model score and spike rate in one small classifier, against each alone.

**Limits:** no artifact removal, and upper-tail pooling may pick up artifacts. DRE-LZSH has no electrode positions, so only a position-blanked model can be tested there; the chosen method is rerun on HUP with positions blanked before that. We did not find DRE-LZSH in the model's pretraining config.

**Later, not in this ADR:** earlier model layers, neighbour comparisons, fine-tuning.

## Amendment, 2026-12-11: diagnose before pooling (before any token value was scored)
The candidates above wait. Two questions come first, on HUP, as diagnosis and not as a performance claim.

1. **Do tokens show detected spikes?** A logistic regression (C = 0.01) on single tokens, trained on other subjects (first split repeat), standardised within subject. Training uses up to 2000 spike and 2000 other tokens per subject. Scored **within each contact**, spike tokens against the rest, so a contact's overall look cannot help; contacts need 10 of each. Averaged over contacts, then subjects. **Yes** means a mean AUROC of at least 0.75.
2. **Does spike rate add to the model?** The model's score and spike rate in one small classifier, against the model alone. **Yes** means a paired 95% interval above zero.

| 1 | 2 | Next |
|---|---|---|
| yes | yes | test pooling, with fewer candidates |
| yes | no | the average already carries it: look at earlier layers or more training subjects |
| no | either | pooling cannot recover it: fine-tune, or only combine model and spike rate |

The detector is not ground truth, so "shows spikes" means "shows what the detector finds".
