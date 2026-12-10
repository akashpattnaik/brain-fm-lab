# Annotated interictal discharges (spike detector validation)
- **Source and version:** NEMAR nm000360, a BIDS copy of Figshare 10.6084/m9.figshare.26131978 (Falach et al., Sci Data 2024)
- **License / access:** CC BY-NC 4.0 per the BIDS copy; the Figshare record conflicts. Open ([../licenses.md](../licenses.md))
- **Subjects:** 25 (Tel Aviv 9, UCLA 16)
- **Size:** 272 MB zip, about 77 min of EDF
- **Signals:** 1000 Hz, referenced to a scalp electrode, some bipolar derivations; sleep
- **Task labels:** about 852 expert-marked discharges. Annotation is partial: full montage for 10 subjects, three mesial channels for 15.
- **Use:** choosing between spike detectors only
- **Location:** `data/falach/`, fetched and checksummed by `scripts/score_spike_detectors.py`
- **Pretraining overlap:** yes
