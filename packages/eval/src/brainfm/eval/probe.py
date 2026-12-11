"""Patient-wise cross-validated logistic regression over blocks of contact features (ADR 0011)."""

from collections.abc import Sequence

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.kernel_approximation import Nystroem
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

from brainfm.data.regions import REGIONS

Block = tuple[str, Sequence[str]]  # kind ("linear", "rbf" or "region") and columns


def design(train: pd.DataFrame, others: pd.DataFrame, blocks: list[Block], gamma: float, seed: int):
    """Feature matrices; every transform is fitted on `train` without labels."""
    parts_train, parts_other = [], []
    for kind, columns in blocks:
        columns = list(columns)
        if kind == "region":
            one_hot = [
                np.stack([f[columns[0]] == r for r in REGIONS], 1).astype(float)
                for f in (train, others)
            ]
            a, b = one_hot
        else:
            scaler = StandardScaler().fit(train[columns])
            a, b = scaler.transform(train[columns]), scaler.transform(others[columns])
            if kind == "rbf":
                rbf = Nystroem(gamma=gamma, n_components=min(200, len(a)), random_state=seed)
                a, b = rbf.fit_transform(a), rbf.transform(b)
            elif kind != "linear":
                raise ValueError(f"unknown block kind {kind!r}")
        parts_train.append(a)
        parts_other.append(b)
    return np.hstack(parts_train), np.hstack(parts_other)


def _fit_predict(x, y, x_new, c):
    model = LogisticRegression(C=c, max_iter=5000).fit(x, y)
    return model.decision_function(x_new)


def mean_auroc(labels: np.ndarray, scores: np.ndarray, groups: np.ndarray) -> float:
    values = [
        roc_auc_score(labels[groups == g], scores[groups == g])
        for g in np.unique(groups)
        if 0 < labels[groups == g].sum() < (groups == g).sum()
    ]
    return float(np.mean(values)) if values else float("nan")


def _score_fold(frame, blocks, label, row_fold, held_out, cs, gammas, seed):
    """Choose settings on the training folds, refit, and score the held-out fold."""
    train, test = frame[row_fold != held_out], frame[row_fold == held_out]
    y = train[label].to_numpy(bool)
    groups = train["subject"].to_numpy()
    folds = row_fold[row_fold != held_out]  # the other folds are the inner folds
    matrices = {g: design(train, test, blocks, g, seed) for g in gammas}
    best, choice = -np.inf, (cs[0], gammas[0])
    if len(cs) * len(gammas) > 1:
        for g in gammas:
            x = matrices[g][0]
            for c in cs:
                inner = np.full(len(y), np.nan)
                for k in np.unique(folds):
                    fit, val = folds != k, folds == k
                    if y[fit].any() and not y[fit].all():
                        inner[val] = _fit_predict(x[fit], y[fit], x[val], c)
                done = ~np.isnan(inner)
                value = mean_auroc(y[done], inner[done], groups[done])
                if value > best:
                    best, choice = value, (c, g)
    c, g = choice
    x_train, x_test = matrices[g]
    return _fit_predict(x_train, y, x_test, c)


def cross_validate(
    frame: pd.DataFrame,
    blocks: list[Block],
    label: str,
    fold: dict[str, int],
    cs: Sequence[float],
    gammas: Sequence[float],
    seed: int = 0,
    n_jobs: int = 1,
) -> np.ndarray:
    """One score per row of `frame`, from a model that never saw that patient.

    `fold` maps each patient to its fold in one repeat. Folds run in `n_jobs` processes.
    """
    if not any(kind == "rbf" for kind, _ in blocks):
        gammas = gammas[:1]
    columns = ["subject", label, *dict.fromkeys(c for _, names in blocks for c in names)]
    frame = frame[columns]
    row_fold = np.array([fold[s] for s in frame["subject"]])
    held = np.unique(row_fold)
    found = Parallel(n_jobs=n_jobs)(
        delayed(_score_fold)(frame, blocks, label, row_fold, k, cs, gammas, seed) for k in held
    )
    scores = np.full(len(frame), np.nan)
    for k, values in zip(held, found, strict=True):
        scores[row_fold == k] = values
    return scores
