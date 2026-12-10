# 0004: v1 scope (plan v2)
Status: superseded by [0007](0007-rescope-ieeg-localization.md) (accepted 2026-12-07)

**Context:** The v1 plan ran data, storage and versioning studies before any model result, and included iEEG and two versioning tools.
**Options:** keep the v1 phase order; or narrow to a vertical slice built on an existing benchmark harness.
**Decision:** Adopt [plan v2](../project-plan.md): existing harness first; one task + one baseline + one FM end to end; 2 FMs x 2 EEG tasks; one versioning tool; iEEG and DVC-vs-DataLad deferred to v2; storage study is a separate benchmark after model results.
**Reconciliation with the repo:** namespace packages (ADR 0002) stay, in place of plan v2's single `src/brainfm/`. All Hydra groups live in root `conf/`, replacing per-package config groups. ADR numbers shift: harness is 0005, versioning is 0006.
**Consequences:** First results come sooner. The harness may need its own environment if its pins conflict with our lockfile.
