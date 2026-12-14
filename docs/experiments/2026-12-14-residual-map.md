# Residual map: where the recording adds to the electrode map

Figure: `docs/figures/residual-map-children.png`, from `scripts/residual_map.py`.

**Quantity.** Per contact, the Universal Brain Model's within-subject rank minus the spatial null model's rank
(electrode region and density, no EEG), signed toward the clinicians' call: onset contacts count as model - null,
contacts left in place as null - model. Ranks are the child-trained, five-fold out-of-fold scores averaged over
repeats; the script recomputes them and refuses to run if the per-subject AUROC drifts from the committed values.
Gains are Gaussian-smoothed (9 mm) on the fsaverage surface; points with fewer than 6 subjects within 18 mm are grey.

**Result (children, 100 subjects, 8,223 contacts).** Mean gain is +0.20 on onset contacts and +0.05 on contacts left
in place. The map is positive around the sylvian fissure and temporal-parietal cortex, and negative at the frontal
pole, occipital cortex and the medial surface, where electrode placement alone ranked contacts as well or better.

**Limits.**
- Adults are not mapped: the mean gain over their 36 scored subjects is about +0.01, so the map would be noise
  (the model does not reliably beat the spatial null model there).
- The map is smoothed and pooled across subjects. Coverage differs by region, and the grey mask only counts subjects,
  not contacts or onset zones. Orange regions may reflect few onset contacts rather than a real deficit.
- No uncertainty is shown; a subject-level bootstrap of the map is not done.
- Pretraining data may include these recordings (without clinical labels).

## Per-subject figures

`scripts/subject_figures.py` draws two views of `docs/benchmarks/learning-curve-per-subject.csv` (trained and tested
within each cohort, all training subjects): `subjects-scatter.png` (model against spike rate AUROC, one dot per
subject) and `subjects-ranked.png` (subjects ordered by the model's AUROC, spike rate in the same column). The model is
higher than spike rate in 57 of 100 children and 23 of 36 adults; the mean gain (+0.04, +0.07) comes with large
subject-to-subject spread and a few subjects where the model is far worse. Many children sit at a ceiling near 1.0.
