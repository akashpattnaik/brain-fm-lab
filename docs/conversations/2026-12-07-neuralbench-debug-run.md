# 2026-12-07: NeuralBench debug run
**Decisions:** build on NeuralBench without forking; fork only if a need cannot be met by a plugin. LoRA and iEEG are wanted later.
**Done:** installed `neuralbench==0.4.0` (project now Python >=3.12); downloaded Sleep-EDF cassette (153 recordings, 7.1 GB); debug runs for EEGNet (MPS) and CBraMod linear probe (CPU, `scripts/neuralbench_cpu.py`). Debug metrics are not results.
**Findings:** dropout stays active in the frozen backbone; MPS lacks attention dropout; failed runs are cached.
**Open questions:** ADR 0005/0006 approval; CPU speed for full runs; LaBraM not yet tried.
**Next:** see [../roadmap.md](../roadmap.md).
