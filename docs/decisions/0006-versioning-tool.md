# 0006: Data versioning tool
Status: accepted (2026-12-10; proposed 2026-12-07)

**Context:** One tool. Plan v2's rule was DataLad if raw data is mostly OpenNeuro, DVC if mostly derived caches driven by Hydra. After [0007](0007-rescope-ieeg-localization.md), raw data is on OpenNeuro, which by that rule would point to DataLad.
**Options:** DVC, DataLad.
**Decision:** DVC, because the user asked to keep the existing storage setup, and most of what we version is derived (window caches, embeddings) and driven by Hydra.
**Consequences:** Raw data is pinned by OpenNeuro snapshot plus checksum; derived caches and embeddings go under DVC. Split manifests are small and stay in git. The remote is still undecided.
