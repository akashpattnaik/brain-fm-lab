# 0006: Data versioning tool
Status: **proposed** (2026-12-07), awaiting approval

**Context:** One tool for v1. Rule from plan v2: DataLad if raw data is mostly OpenNeuro; DVC if mostly derived caches driven by Hydra.
**Options:** DVC, DataLad.
**Decision:** DVC. Neither proposed task (ADR 0005) comes from OpenNeuro: Sleep-EDF is on PhysioNet and CHB-MIT on Zenodo.
**Consequences:** Raw data is pinned by source version plus checksum; derived caches, embeddings and checkpoints go under DVC. Split manifests are small and stay in git. NeuralBench manages its own cache, which we do not version. The remote is still undecided.
