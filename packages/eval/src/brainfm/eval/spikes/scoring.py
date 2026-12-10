"""Match detected spikes to expert annotations, channel by channel."""

import numpy as np
import pandas as pd
from scipy.stats import spearmanr


def count_matches(truth: np.ndarray, found: np.ndarray, tolerance_s: float) -> int:
    """One-to-one matches between two sets of times, at most ``tolerance_s`` apart."""
    truth, found = np.sort(truth), np.sort(found)
    i = j = hits = 0
    while i < len(truth) and j < len(found):
        if abs(truth[i] - found[j]) <= tolerance_s:
            hits, i, j = hits + 1, i + 1, j + 1
        elif truth[i] < found[j]:
            i += 1
        else:
            j += 1
    return hits


def rank_correlation(truth: pd.DataFrame, found: pd.DataFrame, channels: list[str]) -> float:
    """Spearman correlation of marked and detected spike counts over ``channels``.

    NaN if there are fewer than three channels or the marked counts are constant. Constant
    detected counts (for example none at all) score 0: they rank nothing.
    """
    marked = truth["channel"].value_counts().reindex(channels, fill_value=0)
    detected = found["channel"].value_counts().reindex(channels, fill_value=0)
    if len(channels) < 3 or marked.nunique() < 2:
        return float("nan")
    if detected.nunique() < 2:
        return 0.0
    return float(spearmanr(marked, detected).statistic)


def score(truth: pd.DataFrame, found: pd.DataFrame, tolerance_s: float = 0.1) -> dict:
    """Precision, sensitivity and F1 over the channels that carry at least one annotation.

    Both frames have columns ``channel`` and ``time_s``. Detections elsewhere are ignored,
    because nobody knows whether those channels were reviewed.
    """
    n_truth = n_found = hits = 0
    for channel, marks in truth.groupby("channel"):
        detected = found.loc[found["channel"] == channel, "time_s"].to_numpy()
        n_truth += len(marks)
        n_found += len(detected)
        hits += count_matches(marks["time_s"].to_numpy(), detected, tolerance_s)
    precision = hits / n_found if n_found else 0.0
    sensitivity = hits / n_truth if n_truth else float("nan")
    total = precision + sensitivity
    return {
        "n_truth": n_truth,
        "n_found": n_found,
        "precision": precision,
        "sensitivity": sensitivity,
        "f1": 2 * precision * sensitivity / total if total else 0.0,
    }
