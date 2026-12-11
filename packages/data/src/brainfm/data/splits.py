"""Patient-wise split manifests: repeated k-fold over patients (ADR 0008).

Each eligible patient gets one fold per repeat. To score fold k, train on the other patients;
their own fold numbers are the inner folds used to choose regularization.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd


def make_manifest(
    patients: pd.DataFrame, label: str, n_folds: int, repeats: int, seed: int
) -> dict:
    """Eligible patients have included contacts both with and without the label."""
    positive = patients[f"n_{label}_included"]
    reason = pd.Series(None, index=patients.index, dtype=object)
    reason[positive == patients["n_included"]] = f"every included contact is {label}"
    reason[positive == 0] = f"no included {label} contact"
    reason[patients["n_included"].fillna(0) == 0] = "no included contacts or no recording"
    eligible = patients[reason.isna()].sort_values("subject")

    rng = np.random.default_rng(seed)
    folds: dict[str, list[int]] = {s: [] for s in eligible["subject"]}
    for _ in range(repeats):
        start = 0
        # deal each implant type round the folds, so folds have a similar SEEG/ECoG mix
        for _, group in eligible.groupby("implant", sort=True):
            for i, subject in enumerate(rng.permutation(group["subject"].to_numpy())):
                folds[str(subject)].append((start + i) % n_folds)
            start += len(group)
    implant = dict(zip(eligible["subject"], eligible["implant"], strict=True))
    return {
        "label": label,
        "scheme": f"{n_folds}-fold by patient, repeated {repeats} times",
        "folds": n_folds,
        "repeats": repeats,
        "seed": seed,
        "patients": {s: {"folds": folds[s], "implant": implant[s]} for s in sorted(folds)},
        "excluded": dict(
            zip(patients.loc[reason.notna(), "subject"], reason.dropna(), strict=True)
        ),
    }


def write_manifest(manifest: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest, indent=2) + "\n")
