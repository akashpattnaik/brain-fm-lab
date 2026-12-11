"""Run the channel and outcome tests of ADR 0015.

Usage: uv run python scripts/surgery_tests.py experiment=headtohead
"""

import json
from pathlib import Path

import hydra
import numpy as np
import pandas as pd
from brainfm.data.config import dataset_config
from brainfm.eval import metrics, run, surgery, tracking
from brainfm.eval.features import contact_features
from brainfm.eval.probe import cross_validate
from omegaconf import DictConfig, OmegaConf
from scipy.special import expit

METHODS = {
    "model": None,
    "conventional": None,
    "signal": [run.SPIKES, run.POWER],  # spikes and band power only
    "null_conrad": None,
    "spikes": None,
}


def probabilities(frame, name: str, folds: dict, exp, seeds: list[int], label: str):
    """(out-of-fold probability per contact, per-subject AUROC), averaged over repeats."""
    cs = [np.inf] if name == "null_conrad" else exp.cs
    found, aurocs = [], []
    for r in range(len(next(iter(folds.values())))):
        blocks = METHODS[name] or run.blocks_for(name, frame, seeds[r])
        fold = {s: f[r] for s, f in folds.items()}
        logits = cross_validate(
            frame, blocks, label, fold, cs, exp.gammas, seeds[r], n_jobs=exp.n_jobs
        )
        found.append(expit(logits))
        aurocs.append(metrics.per_patient(frame, logits, label).set_index("subject")["auroc"])
    return np.mean(found, axis=0), sum(aurocs) / len(aurocs)


def analyse(contacts: pd.DataFrame, patients: pd.DataFrame, n: int) -> pd.DataFrame:
    """Both tests, with and without seizure-free subjects who had no onset contact removed."""
    free = surgery.seizure_free(patients)
    covered = (contacts["soz"] & contacts["resected"]).groupby(contacts["subject"]).any()
    unresected = covered.index[~covered & free.reindex(covered.index)]
    tables = []
    for analysis, part in [
        ("main", contacts),
        ("without_unresected", contacts[~contacts["subject"].isin(unresected)]),
    ]:
        channel = surgery.channel_test(part, free, list(METHODS))
        tables.append(channel.assign(test="channel", analysis=analysis))
        for test, how in [("outcome", surgery.resection_ratio), ("outcome_top", surgery.top_share)]:
            ratios = surgery.outcome_ratios(part, list(METHODS), how)
            tables.append(
                surgery.outcome_auc(ratios, free, n=n).assign(test=test, analysis=analysis)
            )
    columns = ["analysis", "test", "method", "metric", "subjects", "mean", "low", "high"]
    return pd.concat(tables, ignore_index=True)[columns]


def check_reproduces(found: pd.Series, committed: pd.Series, name: str, tolerance=0.005) -> None:
    """Fails on a subject missing from the committed results as well as on a different value."""
    gap = (found - committed.reindex(found.index)).abs()
    if gap.isna().any() or gap.max() > tolerance:
        raise ValueError(f"{name}: does not reproduce the committed results")


@hydra.main(version_base=None, config_path="../conf", config_name="config")
def main(cfg: DictConfig) -> None:
    root = Path(hydra.utils.get_original_cwd())
    record = tracking.provenance(
        root,
        outputs=[
            "docs/benchmarks/surgery-summary.csv",
            "docs/benchmarks/surgery-channel-per-subject.csv",
        ],
    )
    data = dataset_config(cfg.dataset)
    exp = OmegaConf.to_object(
        OmegaConf.merge(OmegaConf.structured(run.ExperimentConfig), cfg.experiment)
    )
    if record.get("git_dirty") or record.get("stale_stages") or exp.shuffle_labels:
        raise ValueError("commit code and refresh data before running")
    derived = root / data.derived
    manifest = json.loads((root / data.split).read_text())
    subjects = sorted(manifest["patients"])
    folds = {s: manifest["patients"][s]["folds"] for s in subjects}
    patients = pd.read_parquet(derived / "tables" / "patients.parquet")
    patients = patients[patients["subject"].isin(subjects)]
    frame = contact_features(derived, "all", subjects, ("pretrained",))
    committed = pd.read_csv(root / "docs/benchmarks/headtohead-per-patient.csv")
    committed = committed[committed["pooling"] == "all"]
    contacts = frame[["subject", "soz", "resected"]].astype({"soz": bool, "resected": bool})
    for name in METHODS:
        contacts[name], aurocs = probabilities(frame, name, folds, exp, list(cfg.seeds), data.label)
        if name in set(committed["model"]):
            expected = committed[committed["model"] == name].groupby("subject")["auroc"].mean()
            check_reproduces(aurocs, expected, name)
        print(f"scored {name}", flush=True)
    summary = analyse(contacts, patients, exp.bootstrap)
    free = surgery.seizure_free(patients)
    surgery.channel_per_subject(contacts, free, list(METHODS)).to_csv(
        root / "docs/benchmarks/surgery-channel-per-subject.csv", index=False, float_format="%.4f"
    )
    summary.to_csv(root / "docs/benchmarks/surgery-summary.csv", index=False, float_format="%.4f")
    flat = {
        f"{r.test}/{r.analysis}/{r.method}/{r.metric}": r.mean
        for r in summary.itertuples(index=False)
    }
    config = {**OmegaConf.to_container(cfg, resolve=True), **record, "n_patients": len(subjects)}
    print("run:", tracking.log_run(config, flat, {"summary": summary}, exp.wandb))


if __name__ == "__main__":
    main()
