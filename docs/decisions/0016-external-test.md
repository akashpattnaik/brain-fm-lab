# 0016: External test on pediatric ds005398
**Status:** accepted (PR 18, 2026-12-10), when no pediatric recording had been downloaded or scored. Scored once on 2026-12-11 ([results](../experiments/2026-12-11-pediatric-external.md)).

**Question:** do classifiers trained and frozen on HUP localize onset contacts in a second hospital's children, and does the Universal Brain Model beat electrode position there?

**What is already known**
- HUP results (ADRs 0008 to 0015). On HUP the model beat the spatial null by 0.055 overall, **but by 0.085 in SEEG and 0.002 in ECoG** (all contacts).
- Every usable pediatric subject here has grid electrodes (ECoG). A tie on the main comparison would not be surprising.
- Not unseen data or a new task: assume the model saw these recordings in pretraining (no clinical labels), and NeuralBench's onset-zone task includes this dataset through Omni-iEEG.

**Cohort** (OpenNeuro ds005398, git snapshot 96696da; `scripts/count_pediatric.py`, [per subject](../benchmarks/pediatric-eligibility.csv))

| | Detroit | UCLA | Total |
|---|---|---|---|
| Channel test: seizure-free with onset and preserved contacts | 85 | 15 | **100** |
| Outcome test: seizure-free / not | 95 / 40 | 15 / 9 | **110 / 49** |

**Exclusions**
- 18 UCLA subjects recorded as bipolar pairs: a different montage from HUP. This includes the one 200 Hz recording and all depth-electrode subjects.
- Contacts marked bad or without a position. A contact with an unknown (`n/a`) label is left out of any test that needs that label.
- Contact names are matched after removing `POL `/`EEG ` and `-AV`/`-Ref`.

**Frozen classifiers**
- One logistic regression per method, fit once on all 56 HUP subjects. Penalty chosen by cross-validation within HUP over the existing folds and grid.
- Methods: `model`, `null_conrad` (spatial null), `signal` (spikes and band power), `spikes`, `conventional` (combined baseline), and the model with positions blanked.
- Penalty: the one with the highest mean per-subject AUROC over the 5 folds of each of the 3 repeats. No refitting, recalibration or threshold change on pediatric data.
- Fitted on 56 subjects, 5993 contacts, at commit da1334f (`scripts/freeze_classifiers.py`, [record](../benchmarks/frozen-classifiers.json)). The files stay out of git (DVC stage `hup_frozen`); scoring refuses a file whose checksum differs.

| Method | C | HUP cross-validated AUROC | SHA-256 |
|---|---|---|---|
| `model` | 0.001 | 0.810 | `8a8c9177c3e785942f8785b7b4b9379e7c592f83f7ae1d08ed7f083ae189e415` |
| `null_conrad` | none | 0.756 | `0e3a1033f38049ed50de55ba916f2753cf316afc6350f0312d3cd15bc8cec99d` |
| `signal` | 1.0 | 0.772 | `30b9fe61cf977a683aff09c01d66af0151d546cd52a7ceb246416cc3ec14e045` |
| `spikes` | 1e-05 | 0.740 | `8b0ea04750ca8fdba2482095b42f14d13331de8b30a8daf94e28d1f93a06cbcb` |
| `conventional` | 0.01 | 0.826 | `b87b49d186a1c46dc5f0e1129352e390a1c78f17296ac11c0467586b02c21370` |
| `model@blank_position` | 0.001 | 0.782 | `c571da913ccabba0005a19c90fd3632569eb3d76c0119338ff4f4f26c947b40b` |

**Processing:** as on HUP: common average over used contacts, 8 s windows, 60 Hz line frequency, the same spike detector, band power, atlas regions (ADR 0011) and within-subject scaling (no labels used). All of each recording is used. Subjects are streamed one at a time; raw files are deleted after features are saved. Nothing is scored until every subject is processed.

**Main test (one):** channel test, onset contacts against contacts left in place in seizure-free subjects. Mean per-subject AUROC, `model` minus `null_conrad`, paired bootstrap over subjects (10,000 draws). **Success:** the 95% interval lies above zero. Anything else is reported as not shown.

**Secondary, reported whatever the main result**
- The same difference against `signal`, `spikes` and `conventional`; blanked-position model against `signal`.
- Average precision, each method's own AUROC, and results by site.

**Outcome test (exploratory)**
- Per subject, the AUROC of a method's scores for resected against preserved contacts. It does not depend on probability scale or on how much was removed (fixes the ADR 0015 flaw).
- Then the AUC of that value for seizure freedom, with a 95% bootstrap interval. A method is informative only if the interval lies above 0.5.
- References: the same for the clinicians' onset contacts, and the fraction of contacts resected.
- Rough power: an AUC of about 0.64 or more would likely be detected.

**Limits:** children against adult training data; asleep, about 5.6 minutes median; two centres, no depth electrodes; Detroit is already average-referenced; atlas regions come from an adult template; no clinical context beyond electrode position.

**Changes:** only as dated amendments that say whether any pediatric score had been seen.

## Amendment, 2026-12-11: long recordings (no pediatric score had been seen)
- "About 5.6 minutes median" does not hold for UCLA: its files have a median of 2.1 GB and one trial recording lasted 91 minutes. Loading one whole ran out of memory.
- Recordings are processed in consecutive pieces of about 304 s (38 windows), each handled as HUP handles a separate run. All data is still used. Recordings under about 456 s are unchanged.
- Run on HUP, the streaming code reproduced the cached spikes, regions, band power and embeddings exactly (14 recordings from 7 subjects).

## Amendment, 2026-12-11: first ten minutes only (no pediatric score had been seen)
- Each recording is capped at its first 608 s (two pieces of 38 windows), replacing "all of each recording is used". Shorter recordings are used whole.
- Why: HUP gave a median of 10 minutes per subject (range 5 to 40). Without a cap some UCLA children would have several times HUP's maximum, and far more than Detroit's.
- Cost: spike rates are noisier than with all the data.

## Amendment, 2026-12-11: blank windows are dropped (no pediatric score had been seen)
- Found after processing: sub-Detroit092, sub-Detroit106 and sub-Detroit128 are blank (every channel constant) in 62 to 88% of their 8 s windows. For sub-Detroit092 this was confirmed in the published file; the other two were not rechecked there. No other pediatric recording and no HUP recording has more than 1% blank contact-windows.
- Rule: a window containing a second in which every channel is constant is dropped. (The first version dropped only wholly blank windows. It kept a window that was 7 s blank in sub-Detroit106 and sub-Detroit128, which made the spike detector fire thousands of times. Tightened after seeing those spike counts, not any score.)
- The other 156 recordings had no wholly blank window and were not rechecked for shorter blank stretches.
- The stretches left are treated as separate runs, so nothing is spliced. Those three subjects are recomputed; no one is excluded.
- Why: blank signal carries no information and inflates spike detections.
- Approved by the user before any scoring. HUP features and the frozen classifiers are unchanged.

