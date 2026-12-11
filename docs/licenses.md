# Licenses and access
Record for every model and dataset before use. Do not assume "open" means unrestricted.
Checked 2026-12-07 and 2026-12-10 from public pages without logging in.

| Item | Type | License / terms | Access | Notes |
|---|---|---|---|---|
| Universal Brain Model weights (`facebook/universal-brain-base`) | weights | CC BY-NC 4.0 | ungated | non-commercial; card excludes clinical diagnosis or decisions about individuals |
| `universal-brain` | code | MIT | open | |
| NeuralBench / neuroai | code | MIT | open | dependency of `universal-brain` |
| HUP iEEG, ds004100 | data | CC0 | open | primary cohort |
| Pediatric iEEG, ds005398 | data | CC0 | open | external cohort |
| Falach IEDs, NEMAR nm000360 | data | CC BY-NC 4.0 (Figshare record conflicts) | open | detector validation only |
| `brainmaze-eeg` (Janca detector) | code | BSD-3-Clause (repo label and PyPI) | open | upstream `eeg_forge` license not checked |
| AiED | code and weights | MIT | open | weights are a pickled object |
| FreeSurfer `fsaverage` (via MNE) | atlas | FreeSurfer Software License: non-commercial academic research | open | region labels for the Conrad null; checked 2026-12-10 |

## Not used
| Item | Reason |
|---|---|
| Omni-iEEG (Hugging Face) | no license declared there; NeuralBench code says CC-BY-4.0 |
| Zurich ds003498, fragility ds003029 and ds003876 | CC0, but no electrode coordinates |
| Falach detector code | no license file |
| SpikeNet2 | CC BY-NC 4.0; weights need credentials |
| Conrad's `FC_toolbox` detector | no license found |
| IEEG.org, MNI Open iEEG Atlas, SWEC-ETHZ | terms not readable |

## This repository
Code: MIT (`LICENSE`). It does not cover the model weights or datasets, which keep the terms above, or the AiED detector, which keeps its own MIT notice (`AIED_LICENSE`).
