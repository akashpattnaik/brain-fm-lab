"""Fit on pediatric subjects, and see for whom the model beats spike rate (ADR 0018).

Usage: uv run python scripts/child_trained.py experiment=headtohead
"""

import json
import sys
from pathlib import Path

import hydra
import numpy as np
import pandas as pd
from brainfm.eval import frozen, metrics, surgery, tracking
from brainfm.eval.features import contact_features
from brainfm.eval.probe import cross_validate
from brainfm.eval.settings import check_pediatric
from omegaconf import DictConfig, OmegaConf
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).parent))
from pooling_experiment import stacked

BOTH = "model+spike_rate"
FACTORS = ("spike_rate", "onset_share", "contacts", "age", "minutes")
FOLDS, REPEATS = 5, 3


def folds_by_site(subjects: list[str], seed: int, k: int = FOLDS) -> dict[str, int]:
    """Subject to fold, each site spread evenly over the folds."""
    rng = np.random.default_rng(seed)
    out, dealt = {}, 0
    for site in sorted({s[:7] for s in subjects}):  # "sub-Det", "sub-UCL"
        for subject in rng.permutation([s for s in subjects if s.startswith(site)]):
            out[str(subject)] = dealt % k
            dealt += 1
    return out


SPLITS = "splits/within_cohort.json"


def load_folds(root: Path, key: str, subjects: list[str]) -> list[dict[str, int]]:
    """The committed folds of each repeat, only if they cover exactly these subjects."""
    folds = json.loads((root / SPLITS).read_text())[key]
    if any(sorted(fold) != sorted(subjects) for fold in folds):
        raise ValueError(f"{SPLITS}: {key} does not match the subjects of this run")
    return folds


def factors(derived: Path, ages: pd.Series, subjects: list[str]) -> pd.DataFrame:
    """One row per subject with the five things of question 2."""
    frame = contact_features(derived, "all", subjects)
    recordings = pd.read_parquet(derived / "tables" / "recordings.parquet")
    group = frame.groupby("subject")
    return pd.DataFrame(
        {
            "spike_rate": group["spike_rate"].mean(),
            "onset_share": group["soz"].mean(),
            "contacts": group.size(),
            "age": ages.reindex(sorted(subjects)).to_numpy(float),
            "minutes": recordings.groupby("subject")["duration_s"].sum().reindex(sorted(subjects))
            / 60,
        }
    )


def who_wins(table: pd.DataFrame) -> pd.DataFrame:
    """Rows of (factor, third, subjects, model, spikes, spearman of the difference)."""
    rows = []
    for name in FACTORS:
        part = table.dropna(subset=[name])
        rho = float(spearmanr(part[name], part["model"] - part["spikes"]).statistic)
        # tied values share a third; a factor too uniform to fill all three is left out
        place = np.floor((part[name].rank(method="average") - 1) * 3 / len(part))
        if place.nunique() < 3:
            continue
        third = place.map({0: "low", 1: "middle", 2: "high"})
        order = pd.Categorical(third, ["low", "middle", "high"], ordered=True)
        for label, rows_in in part.groupby(order, observed=True):
            rows.append(
                (
                    name,
                    label,
                    len(rows_in),
                    rows_in[name].median(),
                    rows_in["model"].mean(),
                    rows_in["spikes"].mean(),
                    rho,
                )
            )
    columns = ["factor", "third", "subjects", "median", "model", "spikes", "spearman"]
    return pd.DataFrame(rows, columns=columns)


@hydra.main(version_base=None, config_path="../conf", config_name="config")
def main(cfg: DictConfig) -> None:
    root = Path(hydra.utils.get_original_cwd())
    record = tracking.provenance(
        root,
        outputs=[
            "docs/benchmarks/child-trained-summary.csv",
            "docs/benchmarks/child-trained-per-subject.csv",
            "docs/benchmarks/model-vs-spikes.csv",
        ],
    )
    if record.get("git_dirty") or record.get("stale_stages"):
        raise ValueError(f"commit code and refresh data first: {record.get('stale_stages')}")
    exp = cfg.experiment
    ped, hup = root / "data/derived/pediatric", root / "data/derived/hup"
    check_pediatric(cfg, ped)
    table = pd.read_csv(root / "docs/benchmarks/pediatric-eligibility.csv")
    table = table[table["channel_test"] | table["outcome_test"]]
    subjects = sorted(table["subject"])
    free = table.set_index("subject")["seizure_free"] == 1
    inside = set(table["subject"][table["channel_test"]])
    frame = contact_features(ped, "all", subjects, ("pretrained", "blank_position"))
    frame = frame[frame["soz_known"]].reset_index(drop=True)

    per = []
    for r, fold in enumerate(load_folds(root, "child_trained", subjects)):
        scores = {}
        for method in frozen.METHODS:
            blocks = frozen.blocks_of(method, frame)
            cs = [np.inf] if method == "null_conrad" else list(exp.cs)
            scores[method] = cross_validate(
                frame, blocks, "soz", fold, cs, [1.0], n_jobs=exp.n_jobs
            )
            print(f"repeat {r} {method} done", flush=True)
        row_fold = np.array([fold[s] for s in frame["subject"]])
        scores[BOTH] = stacked(frame, "soz", row_fold, list(exp.cs))
        columns = ["subject", "soz", "resected", "resected_known"]
        contacts = frame[columns].assign(**scores)
        contacts = contacts[contacts["subject"].isin(inside)]
        contacts = contacts[contacts["soz"] | contacts["resected_known"]]
        per.append(surgery.channel_per_subject(contacts, free, list(scores)).assign(repeat=r))
    per = (
        pd.concat(per)
        .groupby(["method", "subject"], as_index=False)[["auroc", "average_precision"]]
        .mean()
    )

    adult = pd.read_csv(root / "docs/benchmarks/pediatric-channel-per-subject.csv")
    n = exp.bootstrap
    rows = []
    for metric in ("auroc", "average_precision"):
        child = per.pivot(index="subject", columns="method", values=metric)
        before = adult.pivot(index="subject", columns="method", values=metric)
        values = {name: child[name] for name in child.columns}
        values |= {f"{m} - spikes": child[m] - child["spikes"] for m in ("model", BOTH)}
        values |= {
            f"{m}: children - adults": child[m] - before[m].reindex(child.index)
            for m in frozen.METHODS
        }
        for name, v in values.items():
            rows.append((name, metric, len(v), *metrics.bootstrap_mean(v.to_numpy(), n)))
    columns = ["method", "metric", "subjects", "mean", "low", "high"]
    summary = pd.DataFrame(rows, columns=columns)

    # question 2, from the scores already published for each cohort
    people = pd.read_csv(ped.parent.parent / "pediatric/ds005398/participants.tsv", sep="\t")
    wins = []
    ages = pd.to_numeric(people.set_index("participant_id")["age"], errors="coerce")
    ped_scores = adult.pivot(index="subject", columns="method", values="auroc")
    both = factors(ped, ages, sorted(ped_scores.index)).join(ped_scores[["model", "spikes"]])
    wins.append(who_wins(both).assign(cohort="pediatric"))
    patients = pd.read_parquet(hup / "tables" / "patients.parquet").set_index("subject")
    head = pd.read_csv(root / "docs/benchmarks/headtohead-per-patient.csv")
    head = head[head["pooling"] == "all"].groupby(["subject", "model"])["auroc"].mean().unstack()
    ages = pd.to_numeric(patients["age"], errors="coerce")
    both = factors(hup, ages, sorted(head.index)).join(head[["model", "spikes"]])
    wins.append(who_wins(both).assign(cohort="HUP"))
    wins = pd.concat(wins, ignore_index=True)

    out = root / "docs/benchmarks"
    summary.to_csv(out / "child-trained-summary.csv", index=False, float_format="%.4f")
    per.to_csv(out / "child-trained-per-subject.csv", index=False, float_format="%.4f")
    wins.to_csv(out / "model-vs-spikes.csv", index=False, float_format="%.4f")
    flat = {f"{r.method}/{r.metric}": r.mean for r in summary.itertuples(index=False)}
    record["data_md5"]["data/derived/pediatric"] = tracking.tree_md5(ped)
    config = {**OmegaConf.to_container(cfg, resolve=True), **record, "n_patients": len(subjects)}
    print("run:", tracking.log_run(config, flat, {"summary": summary}, exp.wandb))


if __name__ == "__main__":
    main()
