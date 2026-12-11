"""Score the pediatric cohort once with the frozen HUP classifiers (ADR 0016).

Usage: uv run python scripts/score_pediatric.py experiment=headtohead
"""

import json
from pathlib import Path

import hydra
import numpy as np
import pandas as pd
from brainfm.eval import frozen, metrics, surgery, tracking
from brainfm.eval.features import contact_features
from brainfm.eval.settings import check_pediatric
from omegaconf import DictConfig, OmegaConf
from scipy.special import expit
from sklearn.metrics import roc_auc_score

METHODS = list(frozen.METHODS)


def resected_auroc(contacts: pd.DataFrame, column: str) -> pd.Series:
    """Per subject, how well a column ranks resected above preserved contacts."""
    known = contacts[contacts["resected_known"]]
    return pd.Series(
        {s: roc_auc_score(r["resected"], r[column]) for s, r in known.groupby("subject")}
    )


def analyse(contacts: pd.DataFrame, subjects: pd.DataFrame, n: int) -> tuple:
    """(summary table, per-subject channel values). `subjects` is the eligibility table."""
    free = subjects.set_index("subject")["seizure_free"] == 1
    inside = set(subjects["subject"][subjects["channel_test"]])
    channel = contacts[
        contacts["subject"].isin(inside)
        & contacts["soz_known"]
        & (contacts["soz"] | contacts["resected_known"])
    ]
    tables = []
    for site in ("all", *sorted(subjects["site"].unique())):
        names = set(subjects["subject"][subjects["site"] == site]) if site != "all" else inside
        part = channel[channel["subject"].isin(names)]
        if part.empty:
            continue
        result = surgery.channel_test(part, free, METHODS, reference="model")
        tables.append(result.assign(test="channel", site=site))
    per = surgery.channel_per_subject(channel, free, METHODS)
    wide = per.pivot(index="subject", columns="method", values="auroc")
    blind = (wide["model@blank_position"] - wide["signal"]).to_numpy()
    tables.append(
        pd.DataFrame(
            [
                (
                    "model@blank_position - signal",
                    "auroc",
                    len(blind),
                    *metrics.bootstrap_mean(blind),
                )
            ],
            columns=["method", "metric", "subjects", "mean", "low", "high"],
        ).assign(test="channel", site="all")
    )
    outcome = contacts[
        contacts["subject"].isin(set(subjects["subject"][subjects["outcome_test"]]))
    ].assign(clinicians=lambda t: t["soz"].astype(float))
    values = pd.DataFrame({m: resected_auroc(outcome, m) for m in METHODS})
    # a subject with no marked onset contact gives a constant, hence 0.5: no information
    values[surgery.CLINICIANS] = resected_auroc(outcome, "clinicians")
    known = outcome[outcome["resected_known"]]
    values[surgery.FRACTION] = known.groupby("subject")["resected"].mean()
    result = surgery.outcome_auc(values, free, reference="model", n=n)
    tables.append(result.assign(test="outcome", site="all"))
    columns = ["test", "site", "method", "metric", "subjects", "mean", "low", "high"]
    return pd.concat(tables, ignore_index=True)[columns], per


@hydra.main(version_base=None, config_path="../conf", config_name="config")
def main(cfg: DictConfig) -> None:
    root = Path(hydra.utils.get_original_cwd())
    record = tracking.provenance(
        root,
        outputs=[
            "docs/benchmarks/pediatric-summary.csv",
            "docs/benchmarks/pediatric-channel-per-subject.csv",
        ],
    )
    if record.get("git_dirty") or record.get("stale_stages"):
        raise ValueError(f"commit code and refresh data first: {record.get('stale_stages')}")
    derived = root / "data/derived/pediatric"
    check_pediatric(cfg, derived)
    subjects = pd.read_csv(root / "docs/benchmarks/pediatric-eligibility.csv")
    subjects = subjects[subjects["channel_test"] | subjects["outcome_test"]]
    done = set(pd.read_parquet(derived / "tables" / "recordings.parquet")["subject"])
    if missing := sorted(set(subjects["subject"]) - done):
        raise ValueError(f"not scored until every subject is processed; missing {missing}")
    registered = json.loads((root / "docs/benchmarks/frozen-classifiers.json").read_text())
    frame = contact_features(derived, "all", sorted(done), ("pretrained", "blank_position"))
    columns = ["subject", "soz", "soz_known", "resected", "resected_known"]
    contacts = frame[columns].copy()
    for method, entry in registered["classifiers"].items():
        classifier = frozen.load(root / "data/derived/hup/frozen" / entry["file"], entry["sha256"])
        contacts[method] = expit(frozen.score(classifier, frame))
        if not np.isfinite(contacts[method]).all():
            raise ValueError(f"{method}: non-finite scores")
    summary, per = analyse(contacts, subjects, cfg.experiment.bootstrap)
    out = root / "docs/benchmarks"
    summary.to_csv(out / "pediatric-summary.csv", index=False, float_format="%.4f")
    per.to_csv(out / "pediatric-channel-per-subject.csv", index=False, float_format="%.4f")
    flat = {
        f"{r.test}/{r.site}/{r.method}/{r.metric}": r.mean for r in summary.itertuples(index=False)
    }
    record["data_md5"]["data/derived/pediatric"] = tracking.tree_md5(derived)
    config = {**OmegaConf.to_container(cfg, resolve=True), **record, "n_patients": len(done)}
    print("run:", tracking.log_run(config, flat, {"summary": summary}, cfg.experiment.wandb))


if __name__ == "__main__":
    main()
