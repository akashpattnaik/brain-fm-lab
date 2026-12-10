# 0007: Rescope to iEEG seizure localization
Status: accepted (2026-12-10). Supersedes [0004](0004-v1-scope.md) and [0005](0005-harness-models-tasks.md).

**Context:** Plan v2 benchmarked two EEG foundation models on sleep staging and seizure detection, with iEEG deferred. The user wants one scientific question on intracranial data instead.
**Options:** keep the EEG benchmark and add iEEG later; or replace it with iEEG seizure localization.
**Decision:** Replace it ([plan v3](../project-plan.md)): UBM against a spatial null and interictal spike rate on open iEEG. Added by the user's choice: band-power and untrained-model controls. Data versioning, Hydra and W&B setup unchanged.
**Consequences:** The EEG model and dataset cards are removed (see git history). NeuralBench is dropped as a harness: its iEEG onset-zone task runs on Omni-iEEG, which declares no license on Hugging Face. UBM weights are CC BY-NC 4.0, so the project stays non-commercial.
