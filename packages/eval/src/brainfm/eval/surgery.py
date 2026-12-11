"""Channel and outcome tests against surgery results (ADR 0015).

Takes a contact table with `subject`, boolean `soz` and `resected`, and one column of
predicted probabilities per method, and a patient table with `subject` and `outcome`.
"""

from collections.abc import Sequence

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from brainfm.eval import metrics

FRACTION = "resected_fraction"  # reference: how much was removed, no scores
CLINICIANS = "clinician_soz"  # reference: share of the clinicians' onset zone removed


def seizure_free(patients: pd.DataFrame) -> pd.Series:
    return patients.set_index("subject")["outcome"] == "S"


def channel_contacts(contacts: pd.DataFrame, free: pd.Series) -> pd.DataFrame:
    """Onset contacts and contacts left in place, in seizure-free subjects."""
    keep = contacts["subject"].map(free) & (contacts["soz"] | ~contacts["resected"])
    return contacts[keep]


def resection_ratio(contacts: pd.DataFrame, column: str) -> pd.Series:
    """Per subject, the share of the summed scores that sits on resected contacts."""
    removed = (contacts[column] * contacts["resected"]).groupby(contacts["subject"]).sum()
    return removed / contacts.groupby("subject")[column].sum()


def top_share(contacts: pd.DataFrame, column: str) -> pd.Series:
    """Per subject, the resected share of the top contacts, as many as there are onset ones."""
    return pd.Series(
        {
            subject: rows.nlargest(int(rows["soz"].sum()), column)["resected"].mean()
            for subject, rows in contacts.groupby("subject")
        }
    )


def outcome_ratios(contacts: pd.DataFrame, methods: Sequence[str], how=resection_ratio):
    """Subjects by methods, plus the two references."""
    table = pd.DataFrame({m: how(contacts, m) for m in methods})
    table[FRACTION] = contacts.groupby("subject")["resected"].mean()
    table[CLINICIANS] = resection_ratio(
        contacts.assign(soz_score=contacts["soz"] * 1.0), "soz_score"
    )
    return table


def outcome_auc(
    ratios: pd.DataFrame, free: pd.Series, reference: str = "model", n: int = 10_000, seed: int = 0
) -> pd.DataFrame:
    """AUC of each ratio for seizure freedom, and paired differences, resampling subjects."""
    y = free.reindex(ratios.index).to_numpy(bool)
    values = ratios.to_numpy(float)
    rng = np.random.default_rng(seed)
    draws = []
    while len(draws) < n:
        i = rng.integers(0, len(y), len(y))
        if y[i].any() and not y[i].all():
            draws.append([roc_auc_score(y[i], values[i, j]) for j in range(values.shape[1])])
    draws = pd.DataFrame(draws, columns=ratios.columns)
    point = {c: roc_auc_score(y, ratios[c]) for c in ratios.columns}
    rows = [(c, point[c], draws[c]) for c in ratios.columns]
    pairs = [(reference, c) for c in ratios.columns if c != reference]
    pairs += [(c, FRACTION) for c in ratios.columns if c not in (reference, FRACTION)]
    rows += [(f"{a} - {b}", point[a] - point[b], draws[a] - draws[b]) for a, b in pairs]
    return pd.DataFrame(
        [(name, value, *np.quantile(spread, [0.025, 0.975])) for name, value, spread in rows],
        columns=["method", "mean", "low", "high"],
    ).assign(metric="auc", subjects=len(y))


def channel_per_subject(
    contacts: pd.DataFrame, free: pd.Series, methods: Sequence[str]
) -> pd.DataFrame:
    """One row per seizure-free subject and method; `positive_share` is chance for AP."""
    kept = channel_contacts(contacts, free)
    share = kept.groupby("subject")["soz"].mean()
    return pd.concat(
        [
            metrics.per_patient(kept, kept[m].to_numpy(), "soz").assign(
                method=m, positive_share=lambda t: t["subject"].map(share)
            )
            for m in methods
        ],
        ignore_index=True,
    )[["subject", "method", "auroc", "average_precision", "positive_share"]]


def channel_test(
    contacts: pd.DataFrame, free: pd.Series, methods: Sequence[str], reference: str = "model"
) -> pd.DataFrame:
    """Mean per-subject AUROC and average precision, pooled AUC, and paired differences."""
    kept = channel_contacts(contacts, free)
    rows, per = [], {}
    for method in methods:
        per[method] = metrics.per_patient(kept, kept[method].to_numpy(), "soz").set_index("subject")
        for metric in ("auroc", "average_precision"):
            values = per[method][metric].to_numpy()
            rows.append((method, metric, len(values), *metrics.bootstrap_mean(values)))
        pooled = roc_auc_score(kept["soz"], kept[method])
        rows.append((method, "pooled_auroc", len(per[method]), pooled, np.nan, np.nan))
    for method in methods:
        if method != reference:
            for metric in ("auroc", "average_precision"):
                diff = (per[reference][metric] - per[method][metric]).to_numpy()
                name = f"{reference} - {method}"
                rows.append((name, metric, len(diff), *metrics.bootstrap_mean(diff)))
    return pd.DataFrame(rows, columns=["method", "metric", "subjects", "mean", "low", "high"])
