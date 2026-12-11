"""Save every contact's out-of-fold score per method, for the brain maps.

Usage: uv run python scripts/export_scores.py experiment=headtohead

Scores are ranks within patient, averaged over split repeats. The recomputed per-patient AUROC
must match the committed results, so the figures cannot drift from the reported numbers.
"""

import json
from pathlib import Path

import hydra
import numpy as np
import pandas as pd
from brainfm.data.config import dataset_config
from brainfm.eval import metrics, run
from brainfm.eval.features import contact_features
from brainfm.eval.figures.brain import percentile_rank
from brainfm.eval.probe import cross_validate
from omegaconf import DictConfig, OmegaConf

OUT = "scores.parquet"


def scores_for(frame, name: str, folds: dict, exp, seeds: list[int], label: str):
    """(mean within-patient rank per contact, mean per-patient AUROC over repeats)."""
    cs = [np.inf] if name == "null_conrad" else exp.cs
    ranks, aurocs = [], []
    for r in range(len(next(iter(folds.values())))):
        fold = {s: f[r] for s, f in folds.items()}
        values = cross_validate(
            frame,
            run.blocks_for(name, frame, seeds[r]),
            label,
            fold,
            cs,
            exp.gammas,
            seeds[r],
            n_jobs=exp.n_jobs,
        )
        ranks.append(
            pd.Series(values, frame.index).groupby(frame["subject"]).transform(percentile_rank)
        )
        aurocs.append(metrics.per_patient(frame, values, label).set_index("subject")["auroc"])
    return sum(ranks) / len(ranks), sum(aurocs) / len(aurocs)


def check_against(committed: pd.DataFrame, name: str, aurocs: pd.Series, tolerance=0.005):
    rows = committed[(committed["pooling"] == "all") & (committed["model"] == name)]
    expected = rows.groupby("subject")["auroc"].mean()
    gap = (aurocs - expected.reindex(aurocs.index)).abs()
    if gap.isna().any() or gap.max() > tolerance:
        raise ValueError(f"{name}: scores do not reproduce the committed AUROC (max {gap.max()})")


@hydra.main(version_base=None, config_path="../conf", config_name="config")
def main(cfg: DictConfig) -> None:
    data = dataset_config(cfg.dataset)
    exp = OmegaConf.to_object(
        OmegaConf.merge(OmegaConf.structured(run.ExperimentConfig), cfg.experiment)
    )
    if exp.shuffle_labels:
        raise ValueError("refusing to export scores for shuffled labels")
    derived = Path(data.derived)
    manifest = json.loads(Path(data.split).read_text())
    subjects = sorted(manifest["patients"])
    folds = {s: manifest["patients"][s]["folds"] for s in subjects}
    frame = contact_features(derived, "all", subjects, ("pretrained",))
    committed = pd.read_csv(Path("docs/benchmarks") / f"{exp.name}-per-patient.csv")
    out = frame[["subject", "contact", "x", "y", "z", data.label]].copy()
    for name in exp.models:
        out[name], aurocs = scores_for(frame, name, folds, exp, list(cfg.seeds), data.label)
        check_against(committed, name, aurocs)
        print(f"{name}: matches committed results", flush=True)
    out.to_parquet(derived / OUT)


if __name__ == "__main__":
    main()
