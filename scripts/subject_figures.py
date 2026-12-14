"""One dot per subject: the model against spike rate, and subjects ranked by the model's AUROC.

Reads docs/benchmarks/learning-curve-per-subject.csv (classifiers trained and tested within each
cohort, every training subject used), the same numbers as the headline figure.

Usage: uv run python scripts/subject_figures.py
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from brainfm.eval.figures import style

COHORTS = {"children": "Children", "adults": "Adults"}


def wide(table: pd.DataFrame, cohort: str) -> pd.DataFrame:
    """Subjects by method, for classifiers trained and tested within `cohort`."""
    rows = table[(table["trained"] == cohort) & (table["scored"] == cohort) & (table["size"] == 0)]
    return rows.pivot(index="subject", columns="method", values="auroc")


def wins(values: pd.DataFrame) -> tuple[int, int]:
    """(subjects where the model scores higher than spike rate, subjects)."""
    return int((values["model"] > values["spikes"]).sum()), len(values)


def scatter(table: pd.DataFrame):
    with style.context():
        fig, axes = plt.subplots(1, 2, figsize=(10, 5.2), layout="constrained")
        for ax, (cohort, title) in zip(axes, COHORTS.items(), strict=True):
            v = wide(table, cohort)
            n_win, n = wins(v)
            ax.fill_between([0, 1], [0, 1], 1, color=style.ACCENT, alpha=0.06, lw=0)
            ax.plot([0, 1], [0, 1], color=style.OTHER, lw=1)
            ax.scatter(v["spikes"], v["model"], s=26, color=style.ACCENT, alpha=0.7, lw=0)
            ax.set(xlim=(0.2, 1.02), ylim=(0.2, 1.02), aspect="equal")
            ax.set_xlabel("Spike rate AUROC")
            ax.set_ylabel("Universal Brain Model AUROC")
            ax.set_title(title, loc="left", fontweight="bold", fontsize=15, pad=26)
            ax.text(0.0, 1.02, f"Model higher than spike rate in {n_win} of {n} subjects",
                    transform=ax.transAxes, color=style.ACCENT, fontsize=11)  # fmt: skip
            ax.text(1.0, 0.23, "Spike rate higher ↘", color=style.MUTED, fontsize=10, ha="right")
    return fig


def ranked(table: pd.DataFrame):
    """Per cohort, subjects left to right by the model's AUROC; spike rate on the same column."""
    plain = {"font.size": 13, "axes.labelsize": 13, "xtick.labelsize": 12, "ytick.labelsize": 12}
    with style.context(), plt.rc_context(plain):
        fig, axes = plt.subplots(2, 1, figsize=(8, 8), layout="constrained", sharey=True)
        fig.suptitle(
            "How well does a foundation model rank a subject's clinician-marked\n"
            "onset-zone contacts above contacts left in place?",
            x=0.0, y=1.01, ha="left", fontsize=15, fontweight="bold",
        )  # fmt: skip
        fig.get_layout_engine().set(rect=(0, 0, 1, 0.86))
        fig.text(
            0.0, 0.925,
            "AUROC: 1 = every onset-zone contact ranked above every preserved one, 0.5 = chance.\n"
            "Universal Brain Model vs spike rate, one column per subject.",
            fontsize=11.5, color=style.MUTED, va="top",
        )  # fmt: skip
        for ax, (cohort, title) in zip(axes, COHORTS.items(), strict=True):
            v = wide(table, cohort).sort_values("model")
            n_win, n = wins(v)
            x = np.arange(len(v))
            lower = np.minimum(v["model"], v["spikes"])
            upper = np.maximum(v["model"], v["spikes"])
            ax.vlines(x, lower, upper, color=style.GRID, lw=1.6)
            ax.scatter(x, v["spikes"], s=22, color=style.OTHER, label="Spike rate", zorder=3)
            ax.scatter(x, v["model"], s=30, color=style.ACCENT, label="Universal Brain Model",
                       zorder=4)  # fmt: skip
            ax.axhline(0.5, color=style.INK, lw=0.8)
            ax.set_xlim(-1, len(v))
            ax.set_xticks([])
            ax.set_ylabel("AUROC (0.5 is chance)")
            ax.set_title(f"{title}: model higher in {n_win} of {n}", loc="left",
                         fontweight="bold", fontsize=15)  # fmt: skip
        axes[1].set_xlabel("Subjects, ordered by model score")
        axes[0].legend(loc="lower right", frameon=False)
    return fig


def main() -> None:
    table = pd.read_csv("docs/benchmarks/learning-curve-per-subject.csv")
    out = Path("docs/figures")
    style.save(scatter(table), out / "subjects-scatter.png", dpi=150)
    style.save(ranked(table), out / "subjects-ranked.png", dpi=150)


if __name__ == "__main__":
    main()
