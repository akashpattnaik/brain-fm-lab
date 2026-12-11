# Universal Brain Model (base)
- **Paper:** in the code repo (`paper/universal_brain_model.pdf`), 2026
- **Code:** https://github.com/facebookresearch/universal-brain
- **Weights:** https://huggingface.co/facebook/universal-brain-base (ungated)
- **License:** weights CC BY-NC 4.0, code MIT ([../licenses.md](../licenses.md))
- **Pretraining:** 526 studies; the public checkpoint used a subset (see below).
- **Revision used:** `dacd78fe5461a94a094c3fbba84858eff74de3a7`, with `universal-brain` 0.1.1
- **Expected input (iEEG):** 500 Hz, 0.1-200 Hz, 50/60 Hz notch, robust scaling, 8 s windows, 3D MNI positions. Reference scheme not stated.
- **Output:** one 768-d token per contact per 0.5 s
- **Requires:** Python 3.12+, neuroai December 2026 release
- **Reported numbers:** not collected
- **Our numbers:** onset-zone AUROC 0.81 on 56 HUP patients ([comparison](../experiments/2026-12-10-model-comparison.md)); 0.10 s per 8 s window on MPS

## Pretraining overlap with HUP
- **The paper** does not name HUP. It says the public weights were trained on the datasets "cleared for release" (section A.4, page 41); we found no list of them, in the paper or the checkpoint's `config.json`.
- **Paper's full model, from the repository:** [`neuralbench_holdout.py` lines 130-135](https://github.com/facebookresearch/universal-brain/blob/8bb91c7dfe6336eb3839436aee4568d4b9bad0ed/universal_brain/neuralbench_holdout.py#L130-L135) says HUP clips from 13 patients sit inside `Ramayya2025Human` recordings, and that study is in [`ieeg.yaml` line 261](https://github.com/facebookresearch/universal-brain/blob/8bb91c7dfe6336eb3839436aee4568d4b9bad0ed/universal_brain/configs/ieeg.yaml#L261). `Bernabei2023Quantitative` ([line 187](https://github.com/facebookresearch/universal-brain/blob/8bb91c7dfe6336eb3839436aee4568d4b9bad0ed/universal_brain/configs/ieeg.yaml#L187)) may be the HUP release itself (not confirmed).
- **Other studies** that file lists with HUP patients (`Wagenaar2015CollaboratingPenn`, `Pattnaik2023Seizure`, `Pattnaik2025Normative`, `Sinha2026Pennepi`) were not found in the iEEG pretraining list.
- **Public checkpoint:** unknown. Report HUP results as "possibly seen in pretraining, without labels".
- **Half precision, checked 2026-12-10:** on 3 recordings, z-scored pooled values differ from full precision by at most 0.001 SD (mean) and 0.011 SD (standard deviation).
