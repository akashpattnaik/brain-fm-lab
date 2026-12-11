"""Linear classifiers fitted once on one cohort and applied unchanged to another (ADR 0016).

Each is stored as JSON: per block its columns and training mean and scale, then the weights.
No pickles, so a file can be read and checked without running anything.
"""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from brainfm.data.regions import REGIONS
from brainfm.eval import run
from brainfm.eval.probe import Block, design, mean_auroc

METHODS = ("model", "null_conrad", "signal", "spikes", "conventional", "model@blank_position")


def blocks_of(method: str, frame: pd.DataFrame) -> list[Block]:
    if method == "signal":
        return [run.SPIKES, run.POWER]
    return run.blocks_for(method, frame, seed=0)  # the seed only matters for untrained


def choose_penalty(
    frame: pd.DataFrame, blocks: list[Block], label: str, folds: dict, cs: list[float]
) -> tuple[float, float]:
    """(C, its cross-validated AUROC): mean over subjects, then over the fold repeats."""
    repeats = len(next(iter(folds.values())))
    totals = np.zeros(len(cs))
    y, groups = frame[label].to_numpy(bool), frame["subject"].to_numpy()
    for r in range(repeats):
        row_fold = np.array([folds[s][r] for s in groups])
        scores = np.zeros((len(cs), len(frame)))
        for k in np.unique(row_fold):
            fit, val = row_fold != k, row_fold == k
            x, x_val = design(frame[fit], frame[val], blocks, 1.0, 0)
            for i, c in enumerate(cs):
                model = LogisticRegression(C=c, max_iter=5000).fit(x, y[fit])
                scores[i, val] = model.decision_function(x_val)
        totals += [mean_auroc(y, s, groups) for s in scores]
    best = int(np.argmax(totals))
    return cs[best], float(totals[best] / repeats)


def fit(frame: pd.DataFrame, blocks: list[Block], label: str, c: float) -> dict:
    """The classifier fitted on every row of `frame`."""
    described = []
    for kind, columns in blocks:
        part = {"kind": kind, "columns": list(columns)}
        if kind == "linear":
            scaler = StandardScaler().fit(frame[list(columns)])
            part |= {"mean": scaler.mean_.tolist(), "scale": scaler.scale_.tolist()}
        elif kind != "region":
            raise ValueError(f"cannot freeze a {kind!r} block")
        described.append(part)
    x, _ = design(frame, frame, blocks, 1.0, 0)
    model = LogisticRegression(C=c, max_iter=5000).fit(x, frame[label].to_numpy(bool))
    return {
        "blocks": described,
        "regions": list(REGIONS),
        "coef": model.coef_[0].tolist(),
        "intercept": float(model.intercept_[0]),
        "c": None if np.isinf(c) else c,
    }


def score(classifier: dict, frame: pd.DataFrame) -> np.ndarray:
    """Decision values (log odds) for each row; nothing is fitted here."""
    parts = []
    for block in classifier["blocks"]:
        if block["kind"] == "region":
            values = frame[block["columns"][0]].to_numpy()
            parts.append(np.stack([values == r for r in classifier["regions"]], 1).astype(float))
        else:
            x = frame[block["columns"]].to_numpy(float)
            parts.append((x - block["mean"]) / np.asarray(block["scale"]))
    return np.hstack(parts) @ np.asarray(classifier["coef"]) + classifier["intercept"]


def save(classifier: dict, path: Path) -> str:
    """Write the classifier and return the file's SHA-256."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(classifier))
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(path: Path, checksum: str) -> dict:
    content = path.read_bytes()
    if hashlib.sha256(content).hexdigest() != checksum:
        raise ValueError(f"{path.name} is not the registered classifier")
    return json.loads(content)
