# 2026-12-10: Universal Brain Model feasibility on 5 HUP patients
**Question:** does the model run on HUP data on the laptop, with the right inputs? No scientific result: nothing was trained and onset-zone labels were not used.

**Setup:** `scripts/download_hup.py`, then `scripts/ubm_feasibility.py`. `universal-brain` 0.1.1, base checkpoint at revision `dacd78fe5461a94a094c3fbba84858eff74de3a7`, torch 2.15.0.
**Patients:** HUP060, HUP112 (SEEG), HUP064, HUP065 (ECoG), HUP132 (256 Hz, 20 min clips). Nine interictal clips, 317 MB.
**Input:** good contacts with coordinates, common average reference, then the model's own preprocessing; 8 s windows.

| Check | Result |
|---|---|
| EDF and `channels.tsv` names | identical in all clips |
| Good contacts with coordinates | all, except 2 in HUP132 |
| Positions received by the model | match ours to 0.00 mm after undoing its 4.348 scale |
| Token order (contacts, then 16 patches) | 4 of 4 perturbed contacts identified |
| CPU and MPS embeddings | relative difference about 1e-7 |
| Speed, CPU | 1.11 s per window (621 s total) |
| Speed, MPS | 0.10 s per window (58 s total) |

**Estimates for all of HUP** (not measured): about 4,500 windows, under 10 minutes on MPS; under 1 GB if one vector per contact per window is saved at half precision. No cloud GPU needed.

**Found on the way**
- Coordinate sidecars say metres; the values are millimetres.
- 256 Hz clips cannot use the model's 0.1-200 Hz band: the low-pass is skipped.
- The model's notch removes both 50 and 60 Hz and their harmonics.
- No anatomical region labels were given to the model; pretraining had them where available.

**Still open:** fsaverage or ICBM152 coordinates.

**Later the same day:** the script now uses the shared loader (`brainfm.data.hup`) and the contact table.
