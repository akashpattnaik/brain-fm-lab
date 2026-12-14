"""Brain maps for adult and pediatric subjects, picked by a stated rule.

Pediatric scores are from classifiers trained on other children (ADR 0019), recomputed here and
checked against the committed per-subject values. Adult scores come from export_scores.py.

Usage: uv run python scripts/pediatric_maps.py experiment=headtohead
"""

import json
import sys
from pathlib import Path

import hydra
import numpy as np
import pandas as pd
from brainfm.eval.features import contact_features
from brainfm.eval.figures import brain, style
from brainfm.eval.settings import check_pediatric
from joblib import Parallel, delayed
from omegaconf import DictConfig

sys.path.insert(0, str(Path(__file__).parent))
from child_trained import load_folds
from learning_curve import REPEATS, blocks_of, fit_and_score, mark_adults, per_subject

METHODS = ("model", "null_conrad")
CASES = ("typical", "works poorly")
TITLES = {"typical": "typical result", "works poorly": "poor result"}


def mapped(frame: pd.DataFrame) -> pd.DataFrame:
    """The contacts the pediatric score uses: onset zone, or left in place."""
    keep = frame["inside"] & (frame["soz"] | (frame["resected_known"] & ~frame["resected"]))
    return frame[keep]


def check(found: pd.Series, committed: pd.Series, tolerance: float = 0.005) -> None:
    gap = (found - committed.reindex(found.index)).abs()
    if gap.isna().any() or gap.max() > tolerance:
        raise ValueError(f"scores do not reproduce the committed AUROC (max {gap.max()})")


def pediatric_scores(root: Path, cs: list[float], n_jobs: int) -> pd.DataFrame:
    """One row per contact with the mean within-subject rank of each method's score."""
    table = pd.read_csv(root / "docs/benchmarks/pediatric-eligibility.csv")
    table = table[table["channel_test"] | table["outcome_test"]]
    free = table.set_index("subject")["seizure_free"] == 1
    inside = set(table["subject"][table["channel_test"] & table["subject"].map(free)])
    frame = contact_features(
        root / "data/derived/pediatric", "all", sorted(table["subject"]), ("pretrained",)
    )
    frame = frame[frame["soz_known"]].reset_index(drop=True)
    frame["inside"] = frame["subject"].isin(inside)
    subjects = sorted(frame["subject"].unique())

    folds = load_folds(root, "curves_children", subjects)
    committed = pd.read_csv(root / "docs/benchmarks/learning-curve-per-subject.csv")
    for method in METHODS:
        cs_used = [np.inf] if method == "null_conrad" else cs

        def fold_scores(repeat: int, k: int, fold: dict, method=method, cs_used=cs_used):
            held = frame["subject"].map(fold) == k
            values = fit_and_score(
                frame[~held], frame[held], blocks_of(method, frame), cs_used, seed=repeat
            )
            return repeat, pd.Series(values, index=frame.index[held])

        found = Parallel(n_jobs=n_jobs)(
            delayed(fold_scores)(r, k, folds[r]) for r in range(REPEATS) for k in range(5)
        )
        ranks, aurocs = [], []
        for r in range(REPEATS):
            scores = pd.concat([v for repeat, v in found if repeat == r]).sort_index()
            aurocs.append(per_subject(frame, scores, channel=True))
            ranks.append(scores.groupby(frame["subject"]).transform(brain.percentile_rank))
        rows = committed[
            (committed["trained"] == "children") & (committed["scored"] == "children")
            & (committed["size"] == 0) & (committed["method"] == method)
        ].set_index("subject")["auroc"]  # fmt: skip
        check(sum(aurocs) / len(aurocs), rows)
        frame[method] = sum(ranks) / len(ranks)
    frame["spikes"] = frame["spike_rate"]
    return frame


@hydra.main(version_base=None, config_path="../conf", config_name="config")
def main(cfg: DictConfig) -> None:
    root = Path(hydra.utils.get_original_cwd())
    out = root / "docs/figures"
    exp = cfg.experiment
    check_pediatric(cfg, root / "data/derived/pediatric")
    children = mapped(pediatric_scores(root, list(exp.cs), exp.n_jobs))
    hup = root / "data/derived/hup"
    scored = pd.read_parquet(hup / "scores.parquet")
    resected = pd.read_parquet(hup / "tables/contacts.parquet")[["subject", "contact", "resected"]]
    scored = scored.merge(resected, on=["subject", "contact"], validate="one_to_one")
    adults = mapped(mark_adults(scored, pd.read_parquet(hup / "tables/patients.parquet")))
    surface = brain.fsaverage_surface()
    chosen = []
    for cohort, label, contacts in [
        ("adults", "Adult subject", adults),
        ("children", "Pediatric subject", children),
    ]:
        aurocs = pd.DataFrame(
            {m: per_subject_all(contacts, m) for m in ("model", "spikes")}
        )  # fmt: skip
        cases = brain.choose_patients(aurocs).set_index("case")["subject"]
        for case in CASES:
            figure = brain.patient_figure(
                contacts, cases[case], ["model", "spikes"], f"{label}: {TITLES[case]}", surface
            )
            slug = case.replace(" ", "-")
            style.save(figure, out / f"map-{cohort}-{slug}.png", dpi=110)
            chosen.append((cohort, case, cases[case], *aurocs.loc[cases[case]]))
    columns = ["cohort", "case", "subject", "model", "spikes"]
    pd.DataFrame(chosen, columns=columns).to_csv(
        out / "map-cases.csv", index=False, float_format="%.3f"
    )
    print(json.dumps([list(map(str, row)) for row in chosen]))


def per_subject_all(contacts: pd.DataFrame, column: str) -> pd.Series:
    """AUROC per subject over the contacts drawn."""
    return per_subject(contacts, contacts[column], channel=False)


if __name__ == "__main__":
    main()
