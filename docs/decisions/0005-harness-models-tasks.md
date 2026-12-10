# 0005: Harness, models, tasks, protocol
Status: superseded by [0007](0007-rescope-ieeg-localization.md) (proposed 2026-12-07, never accepted)

## Context
Plan v2 needs one harness, 2 FMs, 2 tasks and a reproduction tolerance. Repos were read (not run) on 2026-12-07.

## Harness options
| Harness | Last commit | License | Notes |
|---|---|---|---|
| [NeuralBench](https://github.com/facebookresearch/neuroai) | 2026-12-07 | MIT | on PyPI; subject-wise splits; 3 seeds; linear-probe presets |
| [EEG-FM-Bench](https://github.com/xw1216/EEG-FM-Bench) | 2026-06-30 | Apache-2.0 | not examined beyond repo metadata |
| [OmniEEG-Bench](https://github.com/ncclab-sustech/omni-eegbench) | 2026-06-09 | no LICENSE file found | not examined further |
| [AdaBrain-Bench](https://github.com/Jamine-W/AdaBrain-Bench) | 2025-09-05 | MIT | not examined beyond repo metadata |

## Decision
- **Harness:** NeuralBench 0.4.0. It resolves against our lockfile (dry run, same torch/numpy/braindecode), so no separate environment is needed. Installed and debug-run on 2026-12-07 (requires Python >=3.12).
- **FMs:** CBraMod and LaBraM. Both load from ungated braindecode repos on HF, take 200 Hz input, and are supported by the harness.
  - REVE deferred: custom license, pretraining datasets not listed on its card, and the harness config uses `bf16-mixed` (needs Ampere or newer; T4 and P100 are older).
  - BIOT rejected for v1: its checkpoint was trained with CHB-MIT labels.
- **Tasks:** (1) `sleep_stage` on Sleep-EDF (Kemp2000, 78 subjects, 8.1 GB); (2) `seizure` on CHB-MIT (BIDS version, 23 cases, 21.7 GB). Both are the harness's core datasets.
  - Motor imagery rejected: the paper says cross-subject motor imagery is often near dummy level (core dataset: Stieger2021), and BNCI2014_001 has only 9 subjects.
- **Splits:** the harness's subject-wise 60/20/20 (`split_random_state=33`). Export the subject lists to committed manifests in `splits/`.
- **Protocol:** frozen linear probe, `-w linear_probe_flatten`, run by us in the harness. Our adapter is compared with that run.
- **LoRA (wanted, Phase 3):** `-w lora_r4_flatten` after probing works. It shares the probe's head, pooling and optimizer, so the difference isolates the adapters. LoRA trains through the backbone, so cached embeddings cannot be reused and it needs a GPU.
- **Seeds:** 33, 34, 35 as in the harness. They vary the model side only (init, dropout).
- **Reproduced:** mean balanced accuracy within ±2 points of our harness run. For `seizure`, revisit after seeing seed spread.

## Consequences
- The paper's FM numbers are end-to-end fine-tunes reported in figures, so they are context, not probe targets. "Paper value" in `benchmarks/` will often be blank or marked as a different protocol.
- One fixed split: seed std understates uncertainty from which subjects land in test, especially on CHB-MIT (about 5 test cases). Report that caveat.
- The harness probe is trained by gradient descent (AdamW, early stopping), so our probe must do the same; sklearn logistic regression on cached embeddings is not a like-for-like comparison.
- NeuralBench freezes backbone weights but leaves the backbone in train mode, so dropout is active during probe training. Embeddings cached in eval mode are therefore not the same protocol; our adapter must match this or we report the difference.
- The harness also ships EEGNet, ShallowFBCSPNet and feature + LR baselines; check whether `cospectra_log_lr` can serve as the band-power baseline.
