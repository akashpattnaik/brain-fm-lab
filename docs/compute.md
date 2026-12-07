# Compute
- **Laptop (Apple Silicon, MPS):** preprocessing, tests, converters, benchmarking storage, small probing. Set `PYTORCH_ENABLE_MPS_FALLBACK=1`; some ops lack MPS kernels.
- **Free GPUs (verify current limits before relying on them):** Kaggle notebooks (~30 h/week GPU, T4/P100), Colab free (T4, session limits), Lightning Studios free credits, HF ZeroGPU (inference demos only).
- **Pattern:** extract embeddings once on a GPU, store them (versioned), then probe/train heads locally. Make runs short and resumable; keep checkpoints on a persistent remote.
- Hydra `compute=` group: `laptop-mps`, `colab`, `kaggle`.
- Cloud bootstrap script: TODO (`scripts/`).
