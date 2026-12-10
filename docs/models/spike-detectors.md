# Interictal spike detectors
Selection rule: [ADR 0009](../decisions/0009-spike-detector.md). Licenses: [../licenses.md](../licenses.md).

## Janca envelope detector
- **Paper:** Janca et al., Brain Topography 2015
- **Code:** `brainmaze-eeg` (https://github.com/bnelair/brainmaze-eeg), `brainmaze_eeg/spikes/janca.py`
- **Training:** none (statistical model of the signal envelope)
- **Our numbers (Falach):** at the default threshold, median F1 0.41, precision 0.26, sensitivity 0.88. **Primary detector, threshold 4.5** (median per-patient Spearman with expert counts 0.46; 0.44 with the threshold held out).

## AiED
- **Paper:** Quon et al., Clinical Neurophysiology (not read)
- **Code and weights:** https://github.com/ecoglab/aied (`model_aied.pt`, 43 MB)
- **Input:** average reference, 60 Hz notch, 1-250 Hz, 200 Hz
- **Method:** template matching, then a ResNet-18 on a 2 s spectrogram
- **Reported:** F1 0.95 per the README; evaluation split not stated
- **Weights:** pinned by commit and SHA-256; read without running the pickle (`brainfm.eval.spikes.aied_weights`)
- **Our numbers (Falach):** median F1 0.30, precision 0.41, sensitivity 0.28, Spearman 0.39. Port not exact; see ADR 0009.
