# Compute
- **Laptop (Apple Silicon, MPS):** preprocessing, tests, converters, benchmarking storage, small probing. Set `PYTORCH_ENABLE_MPS_FALLBACK=1`; some ops lack MPS kernels.
- **Free GPUs (verify current limits before relying on them):** Kaggle notebooks (~30 h/week GPU, sessions ~12 h, T4 x2 or P100), Colab free (T4, no published quota, sessions up to 12 h, idle timeouts), Lightning Studios free credits, HF ZeroGPU (inference demos only).
- Persist preprocessed caches and embeddings as Kaggle Datasets.
- **Pattern:** extract embeddings once on a GPU, store them (versioned), then probe/train heads locally. Make runs short and resumable; keep checkpoints on a persistent remote.
- **Universal Brain Model base** on the laptop: 0.10 s per 8 s window on MPS, 1.11 s on CPU (36-118 contacts). Set `PYTORCH_ENABLE_MPS_FALLBACK=1`.
- **Kaggle/Colab are not needed for the planned work** (estimates, not measured): about 4,400 HUP windows is about 8 minutes of model time per pass, and the pediatric set about twice that. Control passes (untrained, blanked, shuffled) add under an hour. Revisit if fine-tuning or a larger model comes into scope.
- Hydra `compute=` group: `laptop-mps`, `colab`, `kaggle`.
- Cloud bootstrap script: TODO (`scripts/`).
