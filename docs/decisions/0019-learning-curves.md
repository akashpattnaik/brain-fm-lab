# 0019: What does it take for the model to beat spike counting?
**Status:** accepted, 2026-12-11 (approved by the user). Exploratory: both cohorts have been scored before. No value from this analysis existed when this was written.

**Three experiments**, all on features already computed:
1. **How many people.** Fit `model` and `conventional` on 10, 20, 56 or all available training subjects. Spike rate needs no fitting and is the line to beat.
2. **Which people.** The same, with training subjects from children or from adults (HUP), always scored on the same children. Adults are also scored on adults.
3. **How much is location.** A position-matched null (a nonlinear classifier on x, y, z only), fitted on children.

| Trained on | Scored on | Training sizes |
|---|---|---|
| children | other children (100, channel test) | 10, 20, 56, all (about 127) |
| adults | the same children | 10, 20, all (56) |
| adults | other adults (56, all contacts) | 10, 20, all (about 45) |

**How:** five repeats. Each draws new 5-fold splits and new training subjects at random from outside the fold being scored. Penalty (and RBF width for the null) chosen by 4-fold cross-validation inside the training subjects. A subject's value is the mean over repeats; intervals are a paired bootstrap over scored subjects, which does not capture the choice of training subjects.

**Reading, fixed now**
1. For each row of the table, the smallest size at which model minus spike rate has a 95% interval above zero.
2. At 56 training subjects, children-trained minus adult-trained model on children: an interval above zero means who it learned from matters, not only how many.
3. Model minus position-matched null, both fitted on all other children: an interval above zero means the model adds more than location.

**Limits:** adults and children differ in age, hospital and sleep state at once, so experiment 2 cannot say which of these matters. The model probably saw these recordings in pretraining.

## Amendment, 2026-12-11: spatial null added to the curves (after the results were seen)
`null_conrad` (region and density) is fitted at every size beside the others, so that figures can show it. The three reading rules are unchanged.

## Amendment, 2026-12-11: one scoring definition for both cohorts (after the results were seen)
Adults are now scored as children are: onset-zone contacts against contacts left in place, in seizure-free subjects (36 of 56). Before, adults were scored against all other contacts in all 56. Training is unchanged. `model - null_conrad` at the full training size is also reported. The earlier adult head-to-head results keep their own definition.
