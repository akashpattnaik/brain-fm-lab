"""Draw the result figures from the committed tables and the exported contact scores.

Usage: uv run python scripts/make_figures.py [--models ...] [--patients HUP086 ...]
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import pandas as pd  # noqa: E402
from brainfm.eval import surgery  # noqa: E402
from brainfm.eval.figures import brain, macro, style  # noqa: E402

MODELS = ["model", "conventional", "null_conrad", "spikes", "bandpower", "null_position"]
OTHERS = ["null_conrad", "spikes", "bandpower", "conventional"]
GROUPS = {
    "implant": "Electrodes",
    "outcome": "Surgery outcome",
    "lesion_status": "MRI",
}
MAPS = ["model", "null_conrad", "spikes"]
RENAME = {"outcome": {"S": "seizure-free", "F": "not seizure-free"}}


def channel_slide(summary: pd.DataFrame, contacts: pd.DataFrame, patients: pd.DataFrame, out: Path):
    """The channel-test slide; chance for average precision is the mean positive share."""
    free = surgery.seizure_free(patients[patients["subject"].isin(contacts["subject"])])
    kept = surgery.channel_contacts(contacts, free)
    chance = kept.groupby("subject")["soz"].mean().mean()
    figure = macro.channel_bars(summary, float(chance))
    return style.save(figure, out / "slide-channel.png", dpi=150, tight=False)


def make(
    results: pd.DataFrame,
    patients: pd.DataFrame,
    scores: pd.DataFrame | None,
    out: Path,
    models: list[str],
    chosen: list[str] | None = None,
    surface=None,
) -> list[Path]:
    patients = patients.replace(RENAME)
    others = [m for m in OTHERS if m in models]
    surface = surface or (brain.fsaverage_surface() if scores is not None else None)
    written = [
        style.save(macro.bar_means(results, models), out / "slide-auroc.png", dpi=150, tight=False),
        style.save(macro.lead_bars(results, others), out / "slide-lead.png", dpi=150, tight=False),
        style.save(macro.marker_boxes(results, models), out / "markers.png"),
        style.save(macro.paired_differences(results, others), out / "paired.png"),
    ]
    table = macro.subgroup_table(results, patients, GROUPS, others)
    written.append(style.save(macro.subgroup_forest(table), out / "subgroups.png"))
    table.to_csv(out / "subgroups.csv", index=False, float_format="%.4f")
    if scores is not None:
        auroc = macro.per_patient_auroc(results)
        if chosen:
            cases = pd.DataFrame({"case": "chosen by hand", "subject": chosen})
        else:
            cases = brain.choose_patients(auroc)
        for case, subject in cases.itertuples(index=False):
            implant = patients.set_index("subject").loc[subject, "implant"]
            figure = brain.patient_figure(scores, subject, MAPS, f"{subject} ({implant}): {case}")
            written.append(style.save(figure, out / f"brain-{subject}.png", dpi=95))
        cases.to_csv(out / "brain-cases.csv", index=False)
    return written


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", default="docs/benchmarks/headtohead-per-patient.csv")
    parser.add_argument("--surgery", default="docs/benchmarks/surgery-summary.csv")
    parser.add_argument("--derived", default="data/derived/hup")
    parser.add_argument("--out", default="docs/figures")
    parser.add_argument("--models", nargs="+", default=MODELS)
    parser.add_argument("--patients", nargs="+", help="draw these instead of the rule's picks")
    args = parser.parse_args()
    derived = Path(args.derived)
    path = derived / "scores.parquet"
    written = make(
        pd.read_csv(args.results),
        pd.read_parquet(derived / "tables" / "patients.parquet"),
        pd.read_parquet(path) if path.exists() else None,
        Path(args.out),
        args.models,
        args.patients,
    )
    summary = Path(args.surgery)
    if summary.exists():
        contacts = pd.read_parquet(derived / "tables" / "contacts.parquet")
        subjects = pd.read_csv(args.results)["subject"].unique()
        contacts = contacts[contacts["included"] & contacts["subject"].isin(subjects)]
        contacts = contacts.astype({"soz": bool, "resected": bool})
        patients = pd.read_parquet(derived / "tables" / "patients.parquet")
        written.append(channel_slide(pd.read_csv(summary), contacts, patients, Path(args.out)))
    print(*written, sep="\n")


if __name__ == "__main__":
    main()
