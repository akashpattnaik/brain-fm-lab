"""Compare ways of pooling the model's tokens over time on HUP (ADR 0017).

Usage: uv run python scripts/pooling_experiment.py experiment=headtohead
"""

import json
from pathlib import Path

import hydra
import numpy as np
import pandas as pd
from brainfm.data.config import dataset_config
from brainfm.eval import metrics, pooling, run, tracking
from brainfm.eval.features import contact_features, events_in_windows, zscore
from brainfm.eval.probe import cross_validate, design, mean_auroc
from omegaconf import DictConfig, OmegaConf
from safetensors import safe_open
from sklearn.linear_model import LogisticRegression

MEAN = [("linear", "pretrained")]
CANDIDATES = ("upper", "rare", "event_locked")  # each beside the mean
PER_TOKEN_STEPS = 16  # 0.5 s tokens in an 8 s window


def subject_tokens(derived: Path, recordings: pd.DataFrame, names: list[str]):
    """(times, contacts, 768) over every recording, and which times hold any spike."""
    tokens, events = [], []
    for rec in recordings.sort_values("recording").itertuples():
        with safe_open(derived / "tokens" / f"{rec.recording}.safetensors", framework="np") as f:
            if json.loads(f.metadata()["contacts"]) != list(names):
                raise ValueError(f"{rec.recording}: cached contacts do not match the table")
            values = f.get_tensor("tokens")
        windows = len(values)
        tokens.append(pooling.time_series(values))
        found = events_in_windows(derived, rec.recording, windows)
        events.append(pooling.event_mask(found["time_s"].to_numpy(), windows * PER_TOKEN_STEPS))
    return np.concatenate(tokens), np.concatenate(events)


def add_pooled(frame: pd.DataFrame, derived: Path, recordings: pd.DataFrame) -> tuple:
    """`frame` with each candidate's z-scored columns, and the share of event tokens."""
    parts, shares = [], {}
    for subject, rows in frame.groupby("subject", sort=False):
        tokens, mask = subject_tokens(
            derived, recordings[recordings["subject"] == subject], list(rows["contact"])
        )
        if not mask.any():
            raise ValueError(f"{subject}: no spikes, so no event-locked tokens")
        shares[subject] = float(mask.mean())
        pooled = {
            "upper": pooling.upper(tokens),
            "rare": pooling.rare(tokens),
            "event_locked": tokens[mask].mean(axis=0, dtype=np.float32),
        }
        columns = {
            f"{name}|{i}": column
            for name, values in pooled.items()
            for i, column in enumerate(zscore(values).T)
        }
        parts.append(pd.DataFrame(columns, index=rows.index))
        print(f"pooled {subject}", flush=True)
    return pd.concat([frame, pd.concat(parts)], axis=1), pd.Series(shares)


def columns_of(frame: pd.DataFrame, name: str) -> list[str]:
    return [c for c in frame.columns if c.startswith(f"{name}|")]


def fit_weights(train: pd.DataFrame, columns: list[str], y: np.ndarray, c: float) -> np.ndarray:
    """Probe on the training subjects' means, as weights on standardised-per-subject values."""
    x, _ = design(train, train, [("linear", columns)], 1.0, 0)
    model = LogisticRegression(C=c, max_iter=5000).fit(x, y)
    spread = train[columns].to_numpy().std(axis=0)
    return model.coef_[0] / np.where(spread > 0, spread, 1)


def token_score(frame, label: str, row_fold: np.ndarray, cs: list[float], raw: dict, tokens_of):
    """Score every token with the probe fitted on means, then take the 95th percentile.

    `raw` maps subject to (mean, spread) of its time-averaged embeddings, which standardise its
    tokens. The penalty is chosen on the inner folds by the pooled score's AUROC. Constant
    offsets are left out: they do not change a ranking within a subject.
    """
    columns = columns_of(frame, "pretrained")
    y, groups = frame[label].to_numpy(bool), frame["subject"].to_numpy()
    folds = np.unique(row_fold)
    weights = {}  # (held out, inner or None) -> (k, features), one row per penalty
    for outer in folds:
        for inner in [None, *folds[folds != outer]]:
            fit = (row_fold != outer) & (row_fold != inner if inner is not None else True)
            weights[outer, inner] = np.stack(
                [fit_weights(frame[fit], columns, y[fit], c) for c in cs]
            )
    # every set of weights a subject needs, applied to its tokens in one pass
    found = {}
    for subject in pd.unique(groups):
        fold = row_fold[groups == subject][0]
        keys = [(o, fold) for o in folds if o != fold] + [(fold, None)]
        stacked = np.concatenate([weights[k] for k in keys]) / raw[subject]
        values = pooling.upper_scores(tokens_of(subject), stacked.T)
        found[subject] = {k: values[:, i * len(cs) : (i + 1) * len(cs)] for i, k in enumerate(keys)}
    scores = np.full(len(frame), np.nan)
    for outer in folds:
        totals = np.zeros(len(cs))
        train = row_fold != outer
        for i in range(len(cs)):
            inner = np.full(len(frame), np.nan)
            for subject in pd.unique(groups[train]):
                rows = groups == subject
                inner[rows] = found[subject][outer, row_fold[rows][0]][:, i]
            totals[i] = mean_auroc(y[train], inner[train], groups[train])
        best = int(np.argmax(totals))
        for subject in pd.unique(groups[~train]):
            scores[groups == subject] = found[subject][outer, None][:, best]
    return scores


def stacked(frame, label: str, row_fold: np.ndarray, cs: list[float]) -> np.ndarray:
    """The mean model's score and the spike rate in one small classifier, without leakage."""
    columns = columns_of(frame, "pretrained")
    y = frame[label].to_numpy(bool)
    scores = np.full(len(frame), np.nan)
    for outer in np.unique(row_fold):
        train, test = frame[row_fold != outer], frame[row_fold == outer]
        y_train, inner_folds = y[row_fold != outer], row_fold[row_fold != outer]
        groups = train["subject"].to_numpy()
        trials = np.full((len(cs), len(train)), np.nan)
        for k in np.unique(inner_folds):
            fit, val = inner_folds != k, inner_folds == k
            x, x_val = design(train[fit], train[val], [("linear", columns)], 1.0, 0)
            for i, c in enumerate(cs):
                model = LogisticRegression(C=c, max_iter=5000).fit(x, y_train[fit])
                trials[i, val] = model.decision_function(x_val)
        best = int(np.argmax([mean_auroc(y_train, t, groups) for t in trials]))
        x, x_test = design(train, test, [("linear", columns)], 1.0, 0)
        model = LogisticRegression(C=cs[best], max_iter=5000).fit(x, y_train)
        both = np.c_[trials[best], train["spike_z"]]
        top = LogisticRegression(C=np.inf, max_iter=5000).fit(both, y_train)
        scores[row_fold == outer] = top.decision_function(
            np.c_[model.decision_function(x_test), test["spike_z"]]
        )
    return scores


def summarise(per: pd.DataFrame, implant: pd.Series, n: int) -> pd.DataFrame:
    """Mean per method, and the differences of ADR 0017, overall and by implant."""
    pairs = [(m, "mean") for m in (*CANDIDATES, "token_score")]
    pairs += [(m, b) for m in (*CANDIDATES, "token_score") for b in ("spikes", "conventional")]
    pairs += [("mean+spike_rate", "mean"), ("mean+spike_rate", "spikes")]
    rows = []
    for kind in ("all", *sorted(implant.unique())):
        names = implant.index if kind == "all" else implant[implant == kind].index
        part = per[per["subject"].isin(names)]
        for metric in ("auroc", "average_precision"):
            wide = part.pivot(index="subject", columns="method", values=metric)
            for name in wide.columns:
                rows.append((kind, name, metric, len(wide), *metrics.bootstrap_mean(wide[name], n)))
            for a, b in pairs:
                diff = (wide[a] - wide[b]).to_numpy()
                rows.append(
                    (kind, f"{a} - {b}", metric, len(diff), *metrics.bootstrap_mean(diff, n))
                )
    columns = ["implant", "method", "metric", "subjects", "mean", "low", "high"]
    return pd.DataFrame(rows, columns=columns)


@hydra.main(version_base=None, config_path="../conf", config_name="config")
def main(cfg: DictConfig) -> None:
    root = Path(hydra.utils.get_original_cwd())
    record = tracking.provenance(
        root,
        outputs=["docs/benchmarks/pooling-per-patient.csv", "docs/benchmarks/pooling-summary.csv"],
    )
    if record.get("git_dirty") or record.get("stale_stages"):
        raise ValueError(f"commit code and refresh data first: {record.get('stale_stages')}")
    data = dataset_config(cfg.dataset)
    exp = cfg.experiment
    cs, derived = list(exp.cs), root / data.derived
    manifest = json.loads((root / data.split).read_text())
    subjects = sorted(manifest["patients"])
    folds = {s: manifest["patients"][s]["folds"] for s in subjects}
    recordings = pd.read_parquet(derived / "tables" / "recordings.parquet")
    patients = pd.read_parquet(derived / "tables" / "patients.parquet").set_index("subject")
    frame = contact_features(derived, "all", subjects, ("pretrained",))
    frame, shares = add_pooled(frame, derived, recordings)
    print(f"share of tokens with a spike on any contact: median {shares.median():.2f}")

    def tokens_of(subject: str) -> np.ndarray:
        names = list(frame["contact"][frame["subject"] == subject])
        return subject_tokens(derived, recordings[recordings["subject"] == subject], names)[0]

    # the spread of each subject's time-averaged embeddings, to standardise its tokens
    raw = {s: tokens_of(s).mean(axis=0, dtype=np.float32).std(axis=0) for s in subjects}
    raw = {s: np.where(v > 0, v, 1) for s, v in raw.items()}

    blocks = {"mean": [("linear", columns_of(frame, "pretrained"))]}
    for name in CANDIDATES:
        blocks[name] = [*blocks["mean"], ("linear", columns_of(frame, name))]
    for name in ("spikes", "conventional"):
        blocks[name] = run.blocks_for(name, frame, seed=0)
    per = []
    for r in range(len(folds[subjects[0]])):
        row_fold = np.array([folds[s][r] for s in frame["subject"]])
        fold = {s: f[r] for s, f in folds.items()}
        scores = {
            name: cross_validate(
                frame, b, data.label, fold, cs, [1.0], n_jobs=exp.n_jobs
            )
            for name, b in blocks.items()
        }  # fmt: skip
        scores["token_score"] = token_score(frame, data.label, row_fold, cs, raw, tokens_of)
        scores["mean+spike_rate"] = stacked(frame, data.label, row_fold, cs)
        for name, values in scores.items():
            table = metrics.per_patient(frame, values, data.label)
            per.append(table.assign(method=name, repeat=r))
            print(f"repeat {r} {name}: AUROC {table['auroc'].mean():.3f}", flush=True)
    per = pd.concat(per, ignore_index=True)
    per = per.groupby(["method", "subject"], sort=False, as_index=False)[
        ["auroc", "average_precision"]
    ].mean()
    summary = summarise(per, patients["implant"].reindex(subjects), exp.bootstrap)
    out = root / "docs/benchmarks"
    per.to_csv(out / "pooling-per-patient.csv", index=False, float_format="%.4f")
    summary.to_csv(out / "pooling-summary.csv", index=False, float_format="%.4f")
    flat = {f"{r.implant}/{r.method}/{r.metric}": r.mean for r in summary.itertuples(index=False)}
    flat["event_token_share_median"] = float(shares.median())
    config = {**OmegaConf.to_container(cfg, resolve=True), **record, "n_patients": len(subjects)}
    print("run:", tracking.log_run(config, flat, {"summary": summary}, exp.wandb))


if __name__ == "__main__":
    main()
