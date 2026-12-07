# brain-fm-lab

Exploring open-source EEG/iEEG foundation models: reproduce published benchmarks, and build a
well-organized data layer comparing EDF vs NWB vs Zarr, with data versioning (DVC vs DataLad),
Hydra configs and W&B tracking. Private repo; laptop (Apple Silicon/MPS) plus free cloud GPUs.

**Start here:** [`docs/README.md`](docs/README.md) (index) and [`docs/roadmap.md`](docs/roadmap.md) (what's next).
Claude Code sessions should read [`CLAUDE.md`](CLAUDE.md) first.

## Layout
- `packages/{core,data,models,eval,bench}`: uv workspace; PEP 420 namespace `brainfm.*` ([ADR 0002](docs/decisions/0002-namespace-packages.md))
- `conf/`: Hydra composition (per-package config groups ship inside packages)
- `docs/`: decisions (ADRs), tool choices, model/dataset cards, benchmarks, experiment logs, Claude session notes
- `data/`: gitignored, managed by DVC/DataLad; never commit data

## Setup
```bash
uv sync                      # create .venv from the workspace lockfile
cp .env.example .env         # fill WANDB_API_KEY / HF_TOKEN yourself; never commit
uv run pre-commit install
uv run pytest
```
