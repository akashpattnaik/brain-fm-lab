"""Do the model's tokens show spikes, and does spike rate add to the model? (ADR 0017)

Usage: uv run python scripts/diagnose_tokens.py experiment=headtohead
"""

import json
import sys
from pathlib import Path

import hydra
import numpy as np
import pandas as pd
from brainfm.data.config import dataset_config
from brainfm.eval import metrics, pooling, tracking
from brainfm.eval.features import contact_features, events_in_windows
from brainfm.eval.probe import cross_validate
from omegaconf import DictConfig, OmegaConf
from safetensors import safe_open
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).parent))
from pooling_experiment import columns_of, stacked

C = 0.01
PER_CLASS = 2000
MIN_TOKENS = 10


def spiking(events: pd.DataFrame, names: list[str], n_tokens: int) -> np.ndarray:
    """(times, contacts): whether the contact has a detection in that token."""
    out = np.zeros((n_tokens, len(names)), dtype=bool)
    for c, name in enumerate(names):
        out[:, c] = pooling.event_mask(events["time_s"][events["channel"] == name], n_tokens)
    return out


def load(derived: Path, recordings: pd.DataFrame, names: list[str]):
    """One subject's tokens (times, contacts, 768) and spike labels (times, contacts)."""
    tokens, labels = [], []
    for rec in recordings.sort_values("recording").itertuples():
        with safe_open(derived / "tokens" / f"{rec.recording}.safetensors", framework="np") as f:
            if json.loads(f.metadata()["contacts"]) != list(names):
                raise ValueError(f"{rec.recording}: cached contacts do not match the table")
            values = f.get_tensor("tokens")
        windows = len(values)
        tokens.append(pooling.time_series(values))
        found = events_in_windows(derived, rec.recording, windows)
        labels.append(spiking(found, names, windows * 16))
    return np.concatenate(tokens), np.concatenate(labels)


def standardiser(tokens: np.ndarray, step: int = 7):
    """Mean and spread per feature over a subject's tokens (every `step`th time); no labels."""
    part = tokens[::step].astype(np.float32).reshape(-1, tokens.shape[-1])
    spread = part.std(axis=0)
    return part.mean(axis=0), np.where(spread > 0, spread, 1)


def sample(tokens, labels, rng, per_class: int = PER_CLASS):
    """Up to `per_class` spike and other tokens, standardised, with their labels."""
    mean, spread = standardiser(tokens)
    flat = labels.ravel()
    picked = []
    for value in (True, False):
        where = np.flatnonzero(flat == value)
        picked.append(rng.choice(where, min(per_class, len(where)), replace=False))
    index = np.concatenate(picked)
    t, c = np.unravel_index(index, labels.shape)
    return (tokens[t, c].astype(np.float32) - mean) / spread, flat[index]


def within_contact(scores: np.ndarray, labels: np.ndarray, least: int = MIN_TOKENS) -> list[float]:
    """AUROC of spike against other tokens for each contact with enough of both."""
    return [
        roc_auc_score(labels[:, c], scores[:, c])
        for c in range(labels.shape[1])
        if least <= labels[:, c].sum() <= len(labels) - least
    ]


@hydra.main(version_base=None, config_path="../conf", config_name="config")
def main(cfg: DictConfig) -> None:
    root = Path(hydra.utils.get_original_cwd())
    record = tracking.provenance(
        root,
        outputs=[
            "docs/benchmarks/token-diagnostic.csv",
            "docs/benchmarks/token-diagnostic-per-subject.csv",
        ],
    )
    if record.get("git_dirty") or record.get("stale_stages"):
        raise ValueError(f"commit code and refresh data first: {record.get('stale_stages')}")
    data, exp = dataset_config(cfg.dataset), cfg.experiment
    derived, cs = root / data.derived, list(exp.cs)
    manifest = json.loads((root / data.split).read_text())
    subjects = sorted(manifest["patients"])
    fold = {s: manifest["patients"][s]["folds"][0] for s in subjects}
    recordings = pd.read_parquet(derived / "tables" / "recordings.parquet")
    frame = contact_features(derived, "all", subjects, ("pretrained",))

    def read(subject):
        names = list(frame["contact"][frame["subject"] == subject])
        return load(derived, recordings[recordings["subject"] == subject], names)

    rng = np.random.default_rng(0)
    samples = {s: sample(*read(s), rng) for s in subjects}
    rows = []
    for held in sorted(set(fold.values())):
        train = [s for s in subjects if fold[s] != held]
        x = np.concatenate([samples[s][0] for s in train])
        y = np.concatenate([samples[s][1] for s in train])
        model = LogisticRegression(C=C, max_iter=300).fit(x, y)
        weights = model.coef_[0].astype(np.float32)
        for s in (s for s in subjects if fold[s] == held):
            tokens, labels = read(s)
            mean, spread = standardiser(tokens)
            scores = np.stack(
                [((tokens[:, c] - mean) / spread) @ weights for c in range(tokens.shape[1])], 1
            )
            values = within_contact(scores, labels)
            if values:
                rows.append((s, float(np.mean(values)), len(values), float(labels.mean())))
            print(f"{s}: {len(values)} contacts", flush=True)
    decode = pd.DataFrame(rows, columns=["subject", "auroc", "contacts", "spike_token_share"])

    # question 2, over every split repeat
    per = []
    for r in range(len(manifest["patients"][subjects[0]]["folds"])):
        folds = {s: manifest["patients"][s]["folds"][r] for s in subjects}
        row_fold = np.array([folds[s] for s in frame["subject"]])
        blocks = [("linear", columns_of(frame, "pretrained"))]
        alone = cross_validate(frame, blocks, data.label, folds, cs, [1.0], n_jobs=exp.n_jobs)
        both = stacked(frame, data.label, row_fold, cs)
        for name, values in (("model", alone), ("model+spike_rate", both)):
            per.append(metrics.per_patient(frame, values, data.label).assign(method=name))
    per = pd.concat(per).groupby(["method", "subject"])[["auroc", "average_precision"]].mean()

    n = exp.bootstrap
    summary = [("spike tokens, within contact", "auroc", len(decode))]
    summary[0] += metrics.bootstrap_mean(decode["auroc"], n)
    for metric in ("auroc", "average_precision"):
        wide = per[metric].unstack("method")
        for name in wide.columns:
            summary.append((name, metric, len(wide), *metrics.bootstrap_mean(wide[name], n)))
        diff = wide["model+spike_rate"] - wide["model"]
        summary.append(
            ("model+spike_rate - model", metric, len(diff), *metrics.bootstrap_mean(diff, n))
        )
    summary = pd.DataFrame(summary, columns=["method", "metric", "subjects", "mean", "low", "high"])
    out = root / "docs/benchmarks"
    summary.to_csv(out / "token-diagnostic.csv", index=False, float_format="%.4f")
    decode.to_csv(out / "token-diagnostic-per-subject.csv", index=False, float_format="%.4f")
    flat = {f"{r.method}/{r.metric}": r.mean for r in summary.itertuples(index=False)}
    config = {**OmegaConf.to_container(cfg, resolve=True), **record, "n_patients": len(subjects)}
    print("run:", tracking.log_run(config, flat, {"summary": summary}, exp.wandb))


if __name__ == "__main__":
    main()
