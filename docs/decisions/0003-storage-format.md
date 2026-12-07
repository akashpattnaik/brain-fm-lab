# 0003: Storage format (EDF vs NWB vs Zarr)
Status: **pending** (Phase 2)

Hypothesis to test: BIDS/EDF for archival, Zarr for training cache, NWB for sharing/iEEG metadata.
Criteria: on-disk size, write time, full-read time, random-window read throughput, partial-channel read, metadata fidelity (annotations, units, electrode locations), tool/viewer support, cloud-friendliness, versioning friendliness.
Results: TBD.
