# 0008: Localization experiment protocol
Status: accepted (2026-12-10), written before any model was run

**Context:** Six comparators, two labels and two cohorts give many ways to find an apparent win. UBM also receives electrode position and has seen these patients' recordings in pretraining.
**Options:** report every comparison on equal footing; or fix one primary test in advance.
**Decision:**
**Primary question (one test):** on HUP onset-zone contacts, does null + UBM beat the position-matched null in per-patient AUROC (paired patient-level bootstrap, 95% interval above zero)?
**Key secondary:** does null + spikes + UBM beat null + spikes? Everything else is exploratory and labelled so.

**Staging**
- **Core:** HUP, onset zone.
- **Then:** resected contacts in good-outcome patients (36), and pediatric transfer. Neither starts until the core result is written up.

**Recording limits (measured 2026-12-10)**
- HUP interictal data is short: median 10 minutes per patient (range 5-40), at 256-1024 Hz, with no stated reference or sleep state. Conrad used whole admissions, so the spike comparator is weaker here. Report this, and test spike-rate stability between a patient's two clips.
- Pediatric clips are about 5.6 minutes median, in sleep, mostly 1000-2000 Hz.

**Preprocessing (fixed in config before results)**
- Drop non-brain and bad channels (HUP files include scalp and EKG channels).
- One reference for all methods and cohorts: common average primary, bipolar as sensitivity check (pediatric files are already average-referenced).
- Same contacts and same time windows for every method. Rules for artifacts, line noise and white matter. 256 Hz files are flagged, since resampling adds nothing above 128 Hz.

**Comparators**
- **Null, Conrad version:** coarse region + electrode density.
- **Null, position-matched:** the same MNI x, y, z that UBM receives, fit nonlinearly across patients. Without this, UBM has an unfair advantage.
- **Spikes:** rate per contact, from the detector chosen below.
- **Band power + logistic regression:** shows whether a foundation model adds anything over simple features.
- **Untrained UBM** (same architecture, random weights, 3 seeds): separates pretraining from architecture and position.
- **UBM position controls:** blanked and shuffled positions.

**Evaluation**
- Leave-one-patient-out, regularization chosen inside the training patients, manifests in `splits/`.
- Contact is the unit of prediction, patient is the unit of statistics.
- Per-patient AUROC and PR-AUC; results split by SEEG (38) and ECoG (20).
- Sample size is modest (56 patients). Estimate the smallest detectable AUROC gain from the null's per-patient spread before running UBM, and report it.
- Position terms and atlas labels are approximate: HUP has MNI coordinates only, no patient imaging.

**Overlap:** results are "patients seen without labels during pretraining". Resolve which studies the public checkpoint used, and whether the UCLA patients are clean, before the run.

**Consequences:** Changing the primary test, preprocessing or detector after seeing HUP results needs a new ADR that says so.

## Data notes, 2026-12-10 (from building the tables; no model or baseline had been run)
- **Cohort:** 56 patients are eligible (SEEG 36, ECoG 20), against 38 and 20 expected above.
- **Contacts:** every method uses contacts marked good in all of a patient's interictal recordings, with coordinates. This drops 13 onset-zone contacts marked bad.
- **Labels:** a contact is onset zone if any interictal recording marks it (only HUP180 differs).
- **Inner folds:** 5, mixed by implant type, seed 0, in `splits/hup_soz.json`.
- **Still to build before the core comparison:** the bipolar sensitivity reference.

## Amendment, 2026-12-10: time pooling (written before any HUP baseline or model result)
**Main analysis (made explicit):** average each contact's 16 patch tokens within a window, then average over all full 8 s windows of all the patient's interictal recordings.
**Two secondary checks.** Neither can replace the primary test, whatever it shows.
1. **First 5 minutes only:** the first 37 windows of the patient's first interictal run. Applies to **every method**, spikes and band power included, so all still see the same data. Asks whether differing recording length affects the result.
2. **Mean plus standard deviation:** for model embeddings only, concatenate the mean with the per-dimension standard deviation across windows (1536 values), using all windows. Asks whether the average loses brief events. Standard deviation is the only variant; no maximum or percentiles.

Report both for the primary and key secondary comparisons.
**Cost:** check 2 doubles the classifier's inputs with 56 patients.

## Amendment, 2026-12-10: the model must also beat the stronger null
**Written after the baseline scores were seen and before any model score** on onset-zone labels.
**Why:** the position-matched null (0.698) scored below the Conrad null (0.757; difference 0.059, 95% CI 0.013-0.104), so passing the primary test alone would not show an advance on the published null.
**Rule:** claim that the model localizes better than a spatial null only if **both** hold, each as a paired patient bootstrap of per-patient AUROC with the 95% interval above zero:
1. `null_position+model` beats `null_position` (the original primary test, unchanged);
2. `null_conrad+model` beats `null_conrad`.

**Details**
- The comparator in 2 is `null_conrad` as reported in [0011](0011-baseline-analysis.md) (unpenalized).
- `null_conrad+model` is L2-penalized like the other combinations, region and density included.
- Needing both is stricter, so no multiple-comparison correction. If only 1 holds, say the model beats position alone and not the published null.
- The time-pooling checks are reported for both. The key secondary test is unchanged.

## Amendment, 2026-12-10: the Conrad comparison, both penalized and not
**Written after code review, before any model score** and before the penalized baseline had been run.
`null_conrad+model` is L2-penalized and `null_conrad` is not, so a gain could come from the penalty. Test 2 above now requires `null_conrad+model` to beat **both** `null_conrad` (as published) and `null_conrad_l2` (the same features with a tuned L2 penalty).

## Amendment, 2026-12-10: 5-fold repeated 3 times replaces leave-one-patient-out
**Written after the baseline scores (leave-one-patient-out) were seen, before any model score.**
**Why:** speed (15 training rounds instead of 56), and guidance to hold out about 20% repeatedly rather than one case at a time ([Varoquaux et al.](https://arxiv.org/abs/1606.05201); their evidence is mostly about leaving out single samples and accuracy, so it applies only in part).
**Rule**
- Patients are split into 5 folds, balanced by implant type, 3 times (`splits/hup_soz.json`, split seed 0). Contacts of a patient are never split.
- A patient's metric is the mean over the 3 repeats. The patient stays the unit of statistics.
- Penalty and RBF width are chosen inside each training set, leaving out one of its 4 folds at a time.
- Models with a random feature map use seed 0, 1, 2 for repeats 1, 2, 3, so the range reported across repeats covers both sources.

**Cost:** training on about 45 patients instead of 55. All baselines are rerun the same way. This replaces the outer and inner scheme above and in [0011](0011-baseline-analysis.md).
