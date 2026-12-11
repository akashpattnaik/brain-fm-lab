"""How many subjects, and which, the model needs to beat spike rate (ADR 0019).

Usage: uv run python scripts/learning_curve.py experiment=headtohead
"""

import json
import sys
from pathlib import Path

import hydra
import numpy as np
import pandas as pd
from brainfm.eval import frozen, metrics, tracking
from brainfm.eval.features import contact_features
from brainfm.eval.probe import _score_fold
from brainfm.eval.settings import check_pediatric
from joblib import Parallel, delayed
from omegaconf import DictConfig, OmegaConf

sys.path.insert(0, str(Path(__file__).parent))
from child_trained import load_folds

REPEATS, INNER = 5, 4
ALL = 0  # training size meaning every subject outside the scored fold
CURVES = {
    ("children", "children"): (10, 20, 56, ALL),
    ("adults", "children"): (10, 20, ALL),
    ("adults", "adults"): (10, 20, ALL),
}
METHODS = ("model", "conventional", "null_conrad")
NULL = "null_position"
GAMMAS = [0.1, 0.5, 2.0]


def draw(pool: list[str], size: int, seed: int) -> list[str]:
    """`size` subjects from the pool without replacement; the whole pool if `size` is ALL."""
    if size == ALL or size >= len(pool):
        return sorted(pool)
    return sorted(np.random.default_rng([seed, size]).choice(pool, size, replace=False).tolist())


def blocks_of(method: str, frame: pd.DataFrame) -> list:
    return [("rbf", ["x", "y", "z"])] if method == NULL else frozen.blocks_of(method, frame)


def penalties(method: str, cs: list[float]) -> list[float]:
    """The spatial null is unpenalised, as everywhere else."""
    return [np.inf] if method == "null_conrad" else cs


def fit_and_score(train, test, blocks, cs: list[float], seed: int) -> np.ndarray:
    """Scores for `test` from a classifier chosen and fitted on `train` alone."""
    columns = ["subject", "soz", *dict.fromkeys(c for _, names in blocks for c in names)]
    both = pd.concat([train[columns], test[columns]], ignore_index=True)
    subjects = sorted(train["subject"].unique())
    inner = {s: i % INNER for i, s in enumerate(np.random.default_rng(seed).permutation(subjects))}
    row_fold = np.r_[train["subject"].map(inner).to_numpy(), np.full(len(test), -1)]
    gammas = GAMMAS if blocks[0][0] == "rbf" else GAMMAS[:1]
    return _score_fold(both, blocks, "soz", row_fold, -1, cs, gammas, seed)


def tasks(frames: dict, folds: dict, repeat: int):
    """(curve, size, method, test subjects, training subjects) for one repeat."""
    for (source, target), sizes in CURVES.items():
        scored = sorted(frames[target]["subject"].unique())
        if source == target:
            fold = folds[target][repeat]
            splits = [
                ([s for s in scored if fold[s] == k], [s for s in scored if fold[s] != k])
                for k in sorted(set(fold.values()))
            ]
        else:
            splits = [(scored, sorted(frames[source]["subject"].unique()))]
        for size in sizes:
            for held, pool in splits:
                train = draw(pool, size, repeat)
                methods = METHODS
                if (source, target) == ("children", "children"):
                    methods = (*METHODS, NULL)
                for method in methods:
                    yield (source, target), size, method, held, train


def score_task(frames, curve, held, train, method, cs, seed):
    source, target = curve
    fit_on = frames[source][frames[source]["subject"].isin(train)]
    test = frames[target][frames[target]["subject"].isin(held)]
    scores = fit_and_score(
        fit_on, test, blocks_of(method, frames[source]), penalties(method, cs), seed
    )
    return pd.Series(scores, index=test.index)


def mark_adults(frame: pd.DataFrame, patients: pd.DataFrame) -> pd.DataFrame:
    """Add the columns that restrict adult scoring the same way as the children's."""
    outcome = patients.set_index("subject")["outcome"]
    return frame.assign(inside=frame["subject"].map(outcome) == "S", resected_known=True)


def per_subject(frame: pd.DataFrame, scores: pd.Series, channel: bool = True) -> pd.Series:
    """AUROC per subject; with `channel`, onset against preserved in seizure-free subjects."""
    part = frame.assign(score=scores)
    if channel:
        part = part[part["inside"] & (part["soz"] | (part["resected_known"] & ~part["resected"]))]
    return metrics.per_patient(part, part["score"].to_numpy(), "soz").set_index("subject")["auroc"]


def summarise(per: pd.DataFrame, n: int) -> pd.DataFrame:
    """Mean per curve, size and method, and the three comparisons of the ADR."""
    wide = per.pivot_table(
        index="subject", columns=["trained", "scored", "size", "method"], values="auroc"
    )
    rows = []
    for key in wide.columns:
        values = wide[key].dropna()
        rows.append((*key, "auroc", len(values), *metrics.bootstrap_mean(values, n)))
        if key[3] == "model":
            spikes = wide[(key[1], key[1], ALL, "spikes")]
            diff = (wide[key] - spikes).dropna()
            rows.append((*key[:3], "model - spikes", "auroc", len(diff),
                         *metrics.bootstrap_mean(diff, n)))  # fmt: skip
    for name, a, b in [
        ("children - adults at 56", ("children", "children", 56, "model"),
         ("adults", "children", ALL, "model")),
        ("model - null_position", ("children", "children", ALL, "model"),
         ("children", "children", ALL, NULL)),
    ]:  # fmt: skip
        diff = (wide[a] - wide[b]).dropna()
        rows.append((a[0], a[1], a[2], name, "auroc", len(diff), *metrics.bootstrap_mean(diff, n)))
    for cohort in ("children", "adults"):
        full = (cohort, cohort, ALL)
        if (*full, "null_conrad") in wide:
            diff = (wide[(*full, "model")] - wide[(*full, "null_conrad")]).dropna()
            rows.append((*full, "model - null_conrad", "auroc", len(diff),
                         *metrics.bootstrap_mean(diff, n)))  # fmt: skip
    columns = ["trained", "scored", "size", "method", "metric", "subjects", "mean", "low", "high"]
    return pd.DataFrame(rows, columns=columns)


@hydra.main(version_base=None, config_path="../conf", config_name="config")
def main(cfg: DictConfig) -> None:
    root = Path(hydra.utils.get_original_cwd())
    record = tracking.provenance(
        root,
        outputs=[
            "docs/benchmarks/learning-curve-summary.csv",
            "docs/benchmarks/learning-curve-per-subject.csv",
        ],
    )
    if record.get("git_dirty") or record.get("stale_stages"):
        raise ValueError(f"commit code and refresh data first: {record.get('stale_stages')}")
    exp = cfg.experiment
    check_pediatric(cfg, root / "data/derived/pediatric")
    table = pd.read_csv(root / "docs/benchmarks/pediatric-eligibility.csv")
    table = table[table["channel_test"] | table["outcome_test"]]
    free = table.set_index("subject")["seizure_free"] == 1
    inside = set(table["subject"][table["channel_test"] & table["subject"].map(free)])
    children = contact_features(
        root / "data/derived/pediatric", "all", sorted(table["subject"]), ("pretrained",)
    )
    children = children[children["soz_known"]].reset_index(drop=True)
    children["inside"] = children["subject"].isin(inside)
    hup = root / "data/derived/hup"
    eligible = json.loads((root / "splits/hup_soz.json").read_text())["patients"]
    adults = contact_features(hup, "all", sorted(eligible), ("pretrained",))
    adults = mark_adults(adults, pd.read_parquet(hup / "tables/patients.parquet"))
    frames = {"children": children, "adults": adults}

    folds = {
        name: load_folds(root, f"curves_{name}", sorted(frame["subject"].unique()))
        for name, frame in frames.items()
    }
    per = []
    for repeat in range(REPEATS):
        todo = list(tasks(frames, folds, repeat))
        found = Parallel(n_jobs=exp.n_jobs, verbose=0)(
            delayed(score_task)(frames, curve, held, train, method, list(exp.cs), repeat)
            for curve, _, method, held, train in todo
        )
        grouped = {}
        for (curve, size, method, _, _), scores in zip(todo, found, strict=True):
            grouped.setdefault((curve, size, method), []).append(scores)
        for (curve, size, method), parts in grouped.items():
            values = per_subject(frames[curve[1]], pd.concat(parts))
            per.append(values.reset_index().assign(
                trained=curve[0], scored=curve[1], size=size, method=method, repeat=repeat
            ))  # fmt: skip
        print(f"repeat {repeat} done", flush=True)
    for target, frame in frames.items():  # spike rate needs no fitting
        values = per_subject(frame, frame["spike_rate"])
        per.append(values.reset_index().assign(
            trained=target, scored=target, size=ALL, method="spikes", repeat=0
        ))  # fmt: skip
    keys = ["trained", "scored", "size", "method", "subject"]
    per = pd.concat(per).groupby(keys, as_index=False)["auroc"].mean()
    summary = summarise(per, exp.bootstrap)
    out = root / "docs/benchmarks"
    summary.to_csv(out / "learning-curve-summary.csv", index=False, float_format="%.4f")
    per.to_csv(out / "learning-curve-per-subject.csv", index=False, float_format="%.4f")
    flat = {
        f"{r.trained}-{r.scored}/{r.size}/{r.method}": r.mean
        for r in summary.itertuples(index=False)
    }
    record["data_md5"]["data/derived/pediatric"] = tracking.tree_md5(
        root / "data/derived/pediatric"
    )
    config = {
        **OmegaConf.to_container(cfg, resolve=True),
        **record,
        "n_patients": len(inside),
        "repeats": list(range(REPEATS)),
        "gammas": GAMMAS,
        "inner_folds": INNER,
    }
    print("run:", tracking.log_run(config, flat, {"summary": summary}, exp.wandb))


if __name__ == "__main__":
    main()
