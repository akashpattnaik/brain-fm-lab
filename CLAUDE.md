# CLAUDE.md: brain-fm-lab

Project: explore EEG/iEEG brain foundation models, reproduce benchmarks, compare EDF/NWB/Zarr storage.
Read `docs/roadmap.md` for current phase and next steps, and `docs/decisions/` for settled choices.

## Rules
- Never print or write secrets (`WANDB_API_KEY`, `HF_TOKEN`, etc.); reference by env var name only.
- Never commit data, checkpoints or `.env`. Data lives under `data/` (gitignored), tracked via DVC/DataLad.
- Repo is **private**; keep it that way.
- Namespace packages (PEP 420): do NOT add `__init__.py` to `packages/*/src/brainfm/`. Only add it inside
  `brainfm/<pkg>/`. Dependency direction: core <- data/models <- eval; bench uses core+data.
- Config via Hydra; every run logs resolved config, git SHA, package versions and data version hash to W&B.
- Splits are versioned manifests (subject/patient-wise), never random window splits.
- Always include non-FM baselines when reporting FM results.

## Workflow conventions
- Decisions: add an ADR in `docs/decisions/NNNN-title.md` (context, options, decision, consequences).
- Tool/library choices: update `docs/tools.md` (chosen, why, rejected).
- Each model/dataset gets a card in `docs/models/` or `docs/datasets/` (license, source, version, expected inputs).
- End of every Claude session: add a short curated summary to `docs/conversations/YYYY-MM-DD-topic.md`
  (decisions, open questions, next steps; no raw transcript, no paths with secrets), and update `docs/roadmap.md`.
- Verify facts that go stale (model lists, licenses, dataset availability) online before relying on them.

## Environment
- Python via `uv` (workspace at repo root). Laptop: Apple Silicon, `PYTORCH_ENABLE_MPS_FALLBACK=1`.
- Heavy runs go to Kaggle/Colab free GPUs; see `docs/compute.md`.
- Commands: `uv sync`, `uv run pytest`, `uv run pre-commit run --all-files`.
