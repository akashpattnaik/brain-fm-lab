# 0010: Data layout
Status: accepted (2026-12-10). Replaces the parked [0003](0003-storage-format.md).

**Context:** HUP interictal data is a few GB in BIDS (EDF). Reading it is small next to running the detector and the model (9 clips, 317 MB: EDF read 0.9 s, model 58 s on MPS, Janca 9 s).
**Options:** convert raw signals (NumPy, Zarr); or keep BIDS and cache what is expensive. For outputs: Parquet, safetensors, Zarr, HDF5.
**Decision**

| What | Format | Where |
|---|---|---|
| Raw recordings | BIDS, unchanged | `data/hup/ds004100/` |
| Contact, recording and patient tables | Parquet | `data/derived/hup/tables/` |
| Spike detections | Parquet, one file per recording | `data/derived/hup/spikes/<detector>/` |
| Model outputs | safetensors, one file per recording: float16 `windows x contacts x 768`, with contact names, window times and model revision | `data/derived/hup/embeddings/<model>/` |
| Split manifest | JSON, in git | `splits/` |

- Derived data is built by `dvc.yaml` stages and pinned in `dvc.lock`, including a hash of the raw folder.
- A contact with no detected spike has no row; rates take contacts from the contact table and durations from the recording table.
- No cache of preprocessed signals.
- Parquet over CSV: 12-19 times smaller on 9 clips, and typed. Safetensors over Zarr: few files, no code execution on load.

**Consequences:** No DVC remote yet, so the cache is local only. Half precision for model outputs must be checked against full precision before it is used. Detections and model outputs are not built yet.
