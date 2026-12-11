"""Draw the result figures from the committed tables and the exported contact scores.

Usage: uv run python scripts/make_figures.py [--models ...] [--patients HUP086 ...]
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import pandas as pd  # noqa: E402
from brainfm.eval.figures import brain, macro, style  # noqa: E402

MODELS = ["model", "conventional", "null_conrad", "spikes", "bandpower", "null_position"]
OTHERS = ["null_conrad", "spikes", "bandpower", "conventional"]
GROUPS = {
    "implant": "Electrodes",
    "outcome": "Surgery outcome",
    "lesion_status": "MRI",
}
MAPS = ["model", "spikes"]
RENAME = {"outcome": {"S": "seizure-free", "F": "not seizure-free"}}


def channel_slide(per_subject: pd.DataFrame, out: Path):
    figure = macro.channel_boxes(per_subject)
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
    parser.add_argument("--channel", default="docs/benchmarks/surgery-channel-per-subject.csv")
    parser.add_argument("--derived", default="data/derived/hup")
    parser.add_argument("--out", default="docs/figures")
    parser.add_argument("--models", nargs="+", default=MODELS)
    parser.add_argument("--patients", nargs="+", help="draw these instead of the rule's picks")
    parser.add_argument("--curves", default="docs/benchmarks/learning-curve-summary.csv")
    parser.add_argument("--transfer", default="docs/benchmarks/pediatric-summary.csv")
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
    channel = Path(args.channel)
    if channel.exists():
        written.append(channel_slide(pd.read_csv(channel), Path(args.out)))
    curves = Path(args.curves)
    if curves.exists():
        table = pd.read_csv(curves)
        for cohort in ("children", "adults"):
            figure = macro.learning_curve(table, cohort)
            written.append(style.save(figure, Path(args.out) / f"curve-{cohort}.png", dpi=150))
            figure = macro.headline_dots(table, cohort)
            written.append(style.save(figure, Path(args.out) / f"headline-{cohort}.png", dpi=150))
    transfer = Path(args.transfer)
    if transfer.exists():
        figure = macro.transfer_dots(pd.read_csv(transfer))
        written.append(style.save(figure, Path(args.out) / "transfer.png", dpi=150))
    print(*written, sep="\n")


if __name__ == "__main__":
    main()
