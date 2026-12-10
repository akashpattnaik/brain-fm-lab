# 0009: Interictal spike detector
Status: accepted (2026-12-10); **Janca at threshold 4.5 only** in this phase (see amendments)

**Context:** Spike rate is one of the comparators. A weak detector would flatter the model.
**Options:** in the table below.
**Decision:**
A search on 2026-12-10 found **no agreed state of the art** for intracranial spike detection and no head-to-head benchmark, so we pick by a test fixed in advance.

| Detector | License | Usable now? | Notes |
|---|---|---|---|
| Janca 2015 envelope, in [brainmaze-eeg](https://github.com/bnelair/brainmaze-eeg) 3.2.0 | BSD-3 (repo label; upstream eeg_forge not checked) | yes, `pip` | most widely used baseline; no training |
| [AiED](https://github.com/ecoglab/aied) (template match + ResNet-18) | MIT | weights in repo (43 MB) | its README claims F1 0.95, split not stated; paper not read |
| [Falach LightGBM](https://github.com/NirLab-TAU/iEEG_ied_detection) | no license file | no weights | cross-subject F1 0.875; trained on our validation set |
| [SpikeNet2](https://github.com/bdsp-core/SpikeNet2) | CC BY-NC 4.0 | weights need credentials | not confirmed to work on iEEG |
| [Conrad's detector](https://github.com/erinconrad/FC_toolbox/tree/main/spike_detector) | none found | MATLAB | used in the spatial-null paper |

- **Import both Janca and AiED**; copy no unlicensed code.
- **AiED safety:** `model_aied.pt` is a pickled model object, which can run code when loaded. Inspect it without executing, extract the weights into a plain state dict, and define the network ourselves. Its notebook is vendored with the MIT notice.
- **Selection rule:** run both with their published defaults on Falach (25 patients, CC BY-NC). The higher cross-patient median F1, scored only on annotated channels with a 100 ms match window, is primary; the other is reported as sensitivity analysis. No threshold tuning on HUP.
- Falach is sleep data and annotated partly by channel, so precision is only estimable on the reviewed channels.

**Result** (25 patients, 3718 channel-level marks; median across patients, interquartile range in brackets):

| Detector | F1 | Precision | Sensitivity | Detections |
|---|---|---|---|---|
| Janca | **0.41** (0.26-0.52) | 0.26 (0.17-0.43) | 0.88 (0.80-0.93) | 12817 |
| AiED | 0.30 (0.11-0.50) | 0.41 (0.18-0.62) | 0.28 (0.17-0.44) | 2288 |

Janca's F1 was higher in 18 patients and AiED's in 7 (Wilcoxon p = 0.05, so the margin is modest). Per-patient values: [../benchmarks/spike-detectors-falach.csv](../benchmarks/spike-detectors-falach.csv). Reproduce with `uv run python scripts/score_spike_detectors.py`.

**How to read it**
- Neither detector agrees closely with the experts. Janca over-detects; AiED misses most marks.
- "Annotated channel" means a channel with at least one mark. Review was partial, so precision may be understated.
- Marks are scored per channel. AiED rejects events on 12 or more channels (its published rule), which can drop widespread discharges.
- Setup: common average of the non-bipolar channels; 50 Hz mains for sub-01..09, 60 Hz otherwise (AiED's second 60 Hz notch kept as published).
- Not comparable with Falach's reported F1 of 0.875, which classified balanced epochs.
- **AiED port is not exact.** On the first 10 min of the authors' sample file: 125 events against their 101, 61 identical, 92% of theirs within 0.5 s of ours. Cause unknown (`scripts/check_aied_port.py`). AiED's score may differ from the original code's.

## Amendment, 2026-12-10 (written before the runs it governs)
**Why:** F1 on individual marks is not what the study uses. The comparator is the **ranking of contacts by spike rate**, and Janca's default threshold looked too low (sensitivity 0.88, precision 0.26).
**Seen when writing this:** the default-setting F1, precision and sensitivity above. No threshold sweep, no rank correlation, no HUP data.
**New rule, replacing the F1 selection rule**
- **Selection metric:** per patient, Spearman correlation between detected and expert-marked spike counts across **all channels** (a channel with no mark counts as zero); then the median over patients.
- **Secondary:** the same correlation on annotated channels only, and channel-wise F1.
- **Janca threshold:** swept over 3.65, 4, 4.5, 5, 6, 7, 8, 10, 12 on Falach. The frozen value maximizes the selection metric. Its performance is also estimated leave-one-patient-out (threshold chosen on the other 24), and that estimate is what is compared with AiED.
- **AiED:** published settings only. This favours Janca, which gets one tuned parameter.
- **Limit:** review was partial, so zero counts on unreviewed channels are not true negatives. This lowers both detectors' correlations.

### Result under the amendment
| Median over patients | Spearman, all channels | Spearman, annotated channels | F1 |
|---|---|---|---|
| Janca, threshold held out per patient | **0.44** (IQR 0.35-0.51) | 0.61 (24 patients) | 0.41 |
| AiED, published settings | 0.39 (IQR 0.31-0.47) | 0.65 (24 patients) | 0.30 |

- **Frozen Janca threshold: 4.5** (median Spearman 0.459 against 0.454 at the default).
- **The threshold hardly affects ranking:** median Spearman stays between 0.44 and 0.46 from 3.65 to 7, so 4.5 is not meaningfully better than its neighbours. F1 does move, peaking at 0.54 at threshold 7.
- **The detectors cannot be told apart on ranking:** Janca higher in 14 patients, AiED in 11 (Wilcoxon p = 0.56), and AiED is ahead on annotated channels only. Janca stays primary by the rule; AiED must be reported alongside it.

The F1 table above is the original default-setting result. The CSV now holds every threshold.

**Consequences:** The spike comparator is noisy, which makes "beats spikes" an easier bar; say so with any such result. HUP clips are short, so spike rates are noisier than in studies using whole admissions.

## Amendment, 2026-12-10: one detector in this phase (written before any HUP spike rate was compared with labels)
**Decision (user):** run **Janca at 4.5 only**. This drops "AiED must be reported alongside it".
**Why:** simpler first phase. Janca is primary under the rule above and was far faster on 9 HUP clips (9 s against 314 s, CPU).
**Cost:** the two could not be told apart on ranking, so results with spikes rest on one detector's choice. State this with them. AiED's code stays and can be added as a sensitivity analysis later.
