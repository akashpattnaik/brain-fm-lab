# 0003: Storage format (EDF vs NWB vs Zarr)
Status: **parked** by [0007](0007-rescope-ieeg-localization.md) (2026-12-10); not part of the current scope

Hypothesis to test: BIDS/EDF for archival, Zarr for training cache, NWB for sharing (and iEEG metadata in v2).
Formats: EDF (and BDF), FIF, NWB (HDF5), Zarr v3, LMDB or per-window `.npy`.
Criteria: on-disk size (with/without compression), write time, full read, random-window read throughput, partial-channel read, metadata fidelity (annotations, channel info, units, electrode positions), tool support (MNE, Braindecode, viewers), cloud/object-store friendliness, versioning friendliness.
Method: separate benchmark, not a Hydra storage x model grid; cold cache (drop caches or data larger than RAM); sweep chunk size for Zarr/HDF5. One accuracy check: does EDF 16-bit quantization change probe results (1 model, 1 task)? Viewer notes: MNE browser / mne-qt-browser, EDFbrowser, NWB Widgets or Neurosift, a small Zarr viewer.
Results: TBD (CSV).
