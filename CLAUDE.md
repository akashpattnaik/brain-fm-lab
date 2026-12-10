# CLAUDE.md: brain-fm-lab

Project: iEEG seizure localization with Meta's Universal Brain Model, compared with a spatial null model and interictal
spike rate. Non-commercial research only. Scope limits are in `docs/project-plan.md`; do not widen them without an ADR.
Read `docs/roadmap.md` for current phase and next steps, and `docs/decisions/` for settled choices.

## Rules
- Never print or write secrets (`WANDB_API_KEY`, `HF_TOKEN`, etc.); reference by env var name only.
- Never commit data, checkpoints or `.env`. Data lives under `data/` (gitignored), versioned with DVC (ADR 0006).
- Repo is **private**; keep it that way.
- Namespace packages (PEP 420): do NOT add `__init__.py` to `packages/*/src/brainfm/`. Only add it inside
  `brainfm/<pkg>/`. Dependency direction: core <- data/models <- eval; bench uses core+data.
- Config via Hydra (all groups in root `conf/`, structured configs); every run logs resolved config, git SHA,
  package versions, data version hash and seed to W&B.
- Splits are versioned manifests (subject/patient-wise), never random window splits.
- Always include non-FM baselines when reporting FM results; at least 3 seeds wherever a result depends on a seed;
  flag pretraining-data overlap.
- Record license and access terms in `docs/licenses.md` before using any model or dataset.

## Workflow conventions
- Tests mirror the code, one test file per Python file with code (`tests/test_layout.py` enforces it and says where).
- All work goes through sectioned pull requests that the user approves and merges. Never merge a PR, and never
  commit or push to `main`.
- One PR at a time: open it, then stop for the user to review, merge and delete the branch. Start the next section
  only when the user says so.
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
- Data: `uv run python scripts/download_hup.py`, then `uv run dvc repro` (tables and split manifest).
