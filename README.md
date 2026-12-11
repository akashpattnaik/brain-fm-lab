# brain-fm-lab

Can a brain foundation model localize the seizure onset zone from intracranial EEG (iEEG)? This project tests Meta's
Universal Brain Model (frozen, with a linear probe) against interictal spike rate, a spatial null model that uses
electrode region and density but no EEG, and a combination of conventional features, on two open datasets.

Research code from a single author. The analyses are largely exploratory and have not been peer reviewed.

## Results

![Onset-zone AUROC in children and adults](docs/figures/headline.png)

AUROC for separating onset-zone contacts from contacts left in place, within each seizure-free subject, averaged
(0.5 is chance). Classifiers were trained and tested within each population with five-fold cross-validation across
subjects; intervals are 95% bootstrap intervals over subjects.

| Population | Subjects scored | Universal Brain Model | Spike rate | Spatial null model | Combined baseline |
|---|---|---|---|---|---|
| Children (ds005398) | 100 | 0.90 (0.87–0.92) | 0.86 | 0.66 | 0.86 |
| Adults (ds004100) | 36 | 0.82 (0.75–0.87) | 0.75 | 0.78 | 0.84 |

- With enough training subjects from the same population, the model beat spike rate (children +0.04, adults +0.07).
  It was not reliably above the spatial null model in adults, and the combined baseline matched or exceeded it in adults.
- With 10 or 20 training subjects it did not beat spike rate.
- A classifier trained on adults and applied to children scored 0.74, above the spatial null model (0.63) and below
  spike rate (0.86).
- The model's pretraining data may include these recordings (without clinical labels); see the limits in
  [`docs/experiments/`](docs/experiments/).

Details, tables and caveats: [children](docs/experiments/2026-12-11-child-trained.md),
[learning curves](docs/experiments/2026-12-11-learning-curves.md),
[adult-to-child test](docs/experiments/2026-12-11-pediatric-external.md). Earlier notes in `docs/experiments/` and
`docs/conversations/` use the first scoring of the adults (all 56 subjects) and are superseded by the results above.

## Data and model

Both datasets are CC0 on OpenNeuro and are not included here. The model weights
([`facebook/universal-brain-base`](https://huggingface.co/facebook/universal-brain-base)) are CC BY-NC 4.0, so the
results and any use of the weights are for non-commercial research. Terms for everything used are in
[`docs/licenses.md`](docs/licenses.md); dataset and model cards are in `docs/datasets/` and `docs/models/`.

## Layout
- `packages/{core,data,models,eval,bench}`: uv workspace; PEP 420 namespace `brainfm.*` ([ADR 0002](docs/decisions/0002-namespace-packages.md))
- `conf/`: all Hydra config groups
- `scripts/`: data download, feature extraction, scoring and figure scripts
- `docs/`: decisions (ADRs), tool choices, model and dataset cards, benchmarks, experiment logs, session notes
- `data/`: gitignored, versioned with DVC (ADR 0006)

## Setup and reproduction
```bash
uv sync                      # create .venv from the workspace lockfile
cp .env.example .env         # fill WANDB_API_KEY / HF_TOKEN yourself; never commit
uv run pre-commit install
uv run pytest
uv run python scripts/download_hup.py   # then: uv run dvc repro
```
The pediatric set is about 110 GB, so its scripts stream one subject at a time; see
[`docs/compute.md`](docs/compute.md). Apple Silicon needs `PYTORCH_ENABLE_MPS_FALLBACK=1`; heavy runs were done on
free cloud GPUs.

## More
[`docs/README.md`](docs/README.md) is the index and [`docs/roadmap.md`](docs/roadmap.md) lists what is next.
[`CLAUDE.md`](CLAUDE.md) holds the working rules used with Claude Code sessions.

## License
Code: MIT ([`LICENSE`](LICENSE)). Model weights and some data keep their own terms (see above).
