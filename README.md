# brain-fm-lab

Exploring open-source EEG foundation models: reproduce benchmark numbers on open data and build a
clean, versioned data layer, with Hydra configs and W&B tracking. A storage-format study follows the
first model results; iEEG is v2. Private repo; laptop (Apple Silicon/MPS) plus free cloud GPUs.

**Start here:** [`docs/README.md`](docs/README.md) (index) and [`docs/roadmap.md`](docs/roadmap.md) (what's next).
Claude Code sessions should read [`CLAUDE.md`](CLAUDE.md) first.

## Layout
- `packages/{core,data,models,eval,bench}`: uv workspace; PEP 420 namespace `brainfm.*` ([ADR 0002](docs/decisions/0002-namespace-packages.md))
- `conf/`: all Hydra config groups
- `docs/`: decisions (ADRs), tool choices, model/dataset cards, benchmarks, experiment logs, Claude session notes
- `data/`: gitignored, managed by the versioning tool (ADR 0006); never commit data

## Setup
```bash
uv sync                      # create .venv from the workspace lockfile
cp .env.example .env         # fill WANDB_API_KEY / HF_TOKEN yourself; never commit
uv run pre-commit install
uv run pytest
```
