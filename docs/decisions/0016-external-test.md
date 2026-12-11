# 0016: External test on pediatric ds005398
**Status:** proposed, 2026-12-10. No pediatric recording has been downloaded or scored. Only label, position and participant tables were read.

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
- Their SHA-256 checksums are added here, and merged, before any pediatric recording is scored. No refitting, recalibration or threshold change on pediatric data.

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
