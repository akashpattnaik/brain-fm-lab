# Compute
- **Laptop (Apple Silicon, MPS):** preprocessing, tests, converters, benchmarking storage, small probing. Set `PYTORCH_ENABLE_MPS_FALLBACK=1`; some ops lack MPS kernels.
- **Free GPUs (verify current limits before relying on them):** Kaggle notebooks (~30 h/week GPU, sessions ~12 h, T4 x2 or P100), Colab free (T4, no published quota, sessions up to 12 h, idle timeouts), Lightning Studios free credits, HF ZeroGPU (inference demos only).
- Persist preprocessed caches and embeddings as Kaggle Datasets.
- **Pattern:** extract embeddings once on a GPU, store them (versioned), then probe/train heads locally. Make runs short and resumable; keep checkpoints on a persistent remote.
- Notes below on NeuralBench are from the superseded EEG scope.
- **NeuralBench locally:** set `NEURALBENCH_CONFIG=$PWD/data/neuralbench/config.json` (local, gitignored; data, cache and results under `data/neuralbench/`; empty `WANDB_HOST`, `CLUSTER` null).
- CBraMod fails on MPS (no attention dropout). Use `uv run python scripts/neuralbench_cpu.py ...`. The harness caches failures and replays them: add `--retry`.
- Hydra `compute=` group: `laptop-mps`, `colab`, `kaggle`.
- Cloud bootstrap script: TODO (`scripts/`).
