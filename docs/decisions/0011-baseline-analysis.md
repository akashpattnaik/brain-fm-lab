# 0011: Baseline analysis choices
Status: accepted (2026-12-10), **committed before any score against onset-zone labels was computed**

**Context:** [0008](0008-localization-protocol.md) names the comparators but leaves details open. Each is a chance to tune toward a result.

## Common to all methods
- Contacts, patients and inner folds from the tables and `splits/hup_soz.json`.
- Leave-one-patient-out. L2 logistic regression, unweighted; strength (and RBF width) chosen by mean per-patient AUROC over the 5 inner folds of the training patients.
- Features: **signal-derived features are z-scored within patient** (spike rate, band power, and later model embeddings). This uses no labels. Position is not.
- Metrics: per-patient AUROC and average precision; patient bootstrap (10,000, seed 0) for means and paired differences; SEEG and ECoG reported separately.

## Comparators
- **Null, Conrad version** (`null_conrad`): region (mesial temporal, temporal neocortex, other) and electrode density; unpenalized, as in the paper.
  - Density at contact i: `sum_j (3/pi) (1 - d_ij^2/r^2)^2 / r^2`, r = largest inter-contact distance in the patient, z-scored within patient.
  - Region: fsaverage `aparc+aseg`, nearest grey-matter voxel. Mesial temporal = hippocampus, amygdala, entorhinal, parahippocampal; temporal neocortex = superior, middle and inferior temporal, banks of STS, fusiform, transverse temporal, temporal pole; all else = other.
- **Null, position-matched** (`null_position`): MNI x, y, z through a Nystroem RBF map (200 components, seed 0).
- **Spikes** (`spikes`): `log(1 + spikes per minute)` from Janca at 4.5, all recordings pooled.
- **Band power** (`bandpower`): log mean power per 8 s window in 1-4, 4-8, 8-13, 13-30, 30-55, 65-115 Hz (50/60 Hz notch first), averaged over windows.
- **Combinations:** `null_position+spikes`, `null_position+bandpower`. In 0008, "null" in the primary and key secondary tests means **`null_position`**.
- Also report the raw within-patient ranking by spike rate (no classifier) and the Spearman correlation of contact spike rates between a patient's first two recordings.

## Deviations from Conrad 2022
- White-matter contacts are kept (nearest grey matter), so every method scores the same contacts; the paper excluded them.
- fsaverage regions, not Brainnetome. The paper does not state its mapping to three categories; the one above is ours.
- Leave-one-patient-out, not 1000 random 2/3 splits. Short interictal clips, not whole admissions.

## Smallest detectable gain
0008 asks for it before the model is run. Use the standard deviation of per-patient AUROC differences between `null_position+spikes` and `null_position`, at 80% power and two-sided 0.05: `2.8 * sd / sqrt(n)`.

**Consequences:** Changing any of this after seeing scores needs a new ADR that says so. The coordinate space (fsaverage or ICBM152) is still unconfirmed; region assignment follows the sidecar (fsaverage).

## Amendment, 2026-12-10: after code review (baseline scores already seen)
- **Added baseline `null_conrad_l2`** (region and density with a tuned L2 penalty), for the comparison in [0008](0008-localization-protocol.md).
- **Seeds:** models using the Nystroem map run with seeds 0, 1 and 2. A patient's metric is the mean over seeds; the range of cohort means across seeds is reported.
- **Same time windows (a bug fix, as 0008 already requires):** spikes are counted only within the full 8 s windows that band power uses, including in the spike-rate stability check.

## Amendment, 2026-12-10: cross-validation scheme
See [0008](0008-localization-protocol.md): 5-fold repeated 3 times, with seeds paired to repeats (replaces leave-one-patient-out, the 5 inner folds, and running every seed on every split).
