"""Patient-level metrics and uncertainty. The contact is predicted, the patient is counted."""

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score


def per_patient(frame: pd.DataFrame, scores: np.ndarray, label: str) -> pd.DataFrame:
    """AUROC and average precision for each patient with both classes."""
    rows = []
    for subject, index in frame.groupby("subject").indices.items():
        y, s = frame[label].to_numpy(bool)[index], np.asarray(scores)[index]
        if 0 < y.sum() < len(y):
            rows.append(
                {
                    "subject": subject,
                    "auroc": roc_auc_score(y, s),
                    "average_precision": average_precision_score(y, s),
                    "prevalence": y.mean(),
                }
            )
    return pd.DataFrame(rows)


def bootstrap_mean(
    values: np.ndarray, n: int = 10_000, seed: int = 0
) -> tuple[float, float, float]:
    """Mean over patients with a 95% percentile interval. Pass differences for paired tests."""
    values = np.asarray(values, dtype=float)
    draws = np.random.default_rng(seed).integers(0, len(values), (n, len(values)))
    low, high = np.quantile(values[draws].mean(axis=1), [0.025, 0.975])
    return float(values.mean()), float(low), float(high)


def smallest_detectable_gain(differences: np.ndarray) -> float:
    """Paired mean difference detectable with 80% power at two-sided 0.05."""
    differences = np.asarray(differences, dtype=float)
    return float(2.8 * differences.std(ddof=1) / np.sqrt(len(differences)))
