"""Group-level figures from the per-patient result tables.

Every function takes a long table with one row per patient, model and split repeat (the
`*-per-patient.csv` files) and returns a matplotlib figure.
"""

from collections.abc import Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from brainfm.eval import metrics
from brainfm.eval.figures import style


def per_patient_auroc(results: pd.DataFrame, pooling: str = "all") -> pd.DataFrame:
    """Patients by models; a patient's value is the mean over split repeats."""
    rows = results[results["pooling"] == pooling]
    return rows.groupby(["subject", "model"])["auroc"].mean().unstack()


def _box_and_dots(
    ax, values: list[np.ndarray], colours: list[str], seed: int = 0, size: int = 16
) -> None:
    rng = np.random.default_rng(seed)
    for i, (data, colour) in enumerate(zip(values, colours, strict=True)):
        ax.boxplot(
            data,
            positions=[i],
            widths=0.55,
            showfliers=False,
            medianprops={"color": style.INK, "linewidth": 1.5},
            boxprops={"color": colour, "linewidth": 1.5},
            whiskerprops={"color": colour},
            capprops={"color": colour},
        )
        ax.scatter(
            i + rng.uniform(-0.18, 0.18, len(data)),
            data,
            s=size,
            color=colour,
            alpha=0.65,
            linewidths=0,
        )
        # the reported numbers are means; the box shows the median
        ax.scatter(i, data.mean(), marker="D", s=size * 2.75, color=style.INK, zorder=5)


def marker_boxes(results: pd.DataFrame, models: Sequence[str], accent: str = "model"):
    """One box per marker, one dot per subject, diamonds at the mean."""
    wide = per_patient_auroc(results)[list(models)].dropna()
    order = list(wide.mean().sort_values(ascending=False).index)
    with style.context():
        figure, ax = plt.subplots(figsize=(1.5 * len(order) + 1, 4.8))
        _box_and_dots(
            ax,
            [wide[m].to_numpy() for m in order],
            [style.ACCENT if m == accent else style.OTHER for m in order],
        )
        for i, m in enumerate(order):
            ax.text(i, 1.04, f"{wide[m].mean():.2f}", ha="center", fontweight="bold")
        ax.axhline(0.5, color=style.MUTED, linewidth=1, linestyle=":")
        ax.text(-0.45, 0.49, "chance", color=style.MUTED, ha="left", va="top")
        ax.set_xticks(range(len(order)), [style.label(m) for m in order])
        ax.set_ylim(min(0.3, wide.min().min() - 0.02), 1.08)
        ax.set_ylabel(f"Onset-zone AUROC, one dot per subject (n = {len(wide)})")
    return figure


def paired_differences(results: pd.DataFrame, others: Sequence[str], reference: str = "model"):
    """Per patient, the reference marker's AUROC minus each other marker's."""
    wide = per_patient_auroc(results)[[reference, *others]].dropna()
    diffs = [(wide[reference] - wide[o]).to_numpy() for o in others]
    with style.context():
        figure, ax = plt.subplots(figsize=(1.7 * len(others) + 1, 4.8))
        _box_and_dots(ax, diffs, [style.ACCENT] * len(others))
        ax.axhline(0, color=style.INK, linewidth=1)
        top = max(d.max() for d in diffs)
        for i, d in enumerate(diffs):
            mean, low, high = metrics.bootstrap_mean(d)
            ax.text(
                i,
                top + 0.04,
                f"{mean:+.3f}\n[{low:+.3f}, {high:+.3f}]\nhigher in {(d > 0).sum()} of {len(d)}",
                ha="center",
                va="bottom",
                fontsize=8,
            )
        ax.set_xticks(range(len(others)), [style.label(o) for o in others])
        ax.set_ylim(min(d.min() for d in diffs) - 0.05, top + 0.22)
        ax.set_ylabel(f"AUROC difference per subject\n{style.inline(reference)} minus method")
    return figure


SLIDE = (13.33, 7.5)  # 16:9


def bar_means(results: pd.DataFrame, models: Sequence[str], accent: str = "model"):
    """Slide: mean AUROC per method with its 95% interval over patients."""
    wide = per_patient_auroc(results)[list(models)].dropna()
    order = list(wide.mean().sort_values(ascending=False).index)
    stats = [metrics.bootstrap_mean(wide[m].to_numpy()) for m in order]
    means, lows, highs = (np.array(v) for v in zip(*stats, strict=True))
    with style.context():
        figure, ax = plt.subplots(figsize=SLIDE)
        figure.subplots_adjust(left=0.09, right=0.98, top=0.97, bottom=0.14)
        x = np.arange(len(order))
        ax.bar(
            x,
            means,
            width=0.62,
            color=[style.ACCENT if m == accent else style.OTHER for m in order],
        )
        ax.errorbar(x, means, [means - lows, highs - means], fmt="none", color=style.INK, capsize=5)
        for at, mean, high in zip(x, means, highs, strict=True):
            ax.text(at, high + 0.015, f"{mean:.2f}", ha="center", fontsize=22, fontweight="bold")
        ax.axhline(0.5, color=style.INK, linewidth=1, linestyle=":")
        ax.text(len(order) - 0.55, 0.512, "chance", color=style.INK, fontsize=13, ha="right")
        ax.set_xticks(x, [style.label(m) for m in order], fontsize=15)
        ax.tick_params(length=0, axis="x")
        ax.set_ylim(0, 1)
        ax.tick_params(axis="y", labelsize=13)
        ax.set_ylabel(f"Onset-zone AUROC\nmean of {len(wide)} subjects, 95% CI", fontsize=15)
    return figure


def lead_bars(results: pd.DataFrame, others: Sequence[str], reference: str = "model"):
    """Slide: the reference's paired lead over each method, with its 95% interval."""
    wide = per_patient_auroc(results)[[reference, *others]].dropna()
    stats = {o: metrics.bootstrap_mean((wide[reference] - wide[o]).to_numpy()) for o in others}
    order = sorted(others, key=lambda o: stats[o][0], reverse=True)
    with style.context():
        figure, ax = plt.subplots(figsize=SLIDE)
        figure.subplots_adjust(left=0.22, right=0.96, top=0.97, bottom=0.14)
        for y, other in enumerate(order):
            mean, low, high = stats[other]
            clear = low > 0 or high < 0
            ax.barh(y, mean, height=0.58, color=style.ACCENT if clear else style.OTHER)
            ax.errorbar(mean, y, xerr=[[mean - low], [high - mean]], color=style.INK, capsize=5)
            ax.text(
                max(high, 0) + 0.006, y, f"{mean:+.3f}", va="center", fontsize=20, fontweight="bold"
            )
        ax.axvline(0, color=style.INK, linewidth=1.2)
        ax.set_yticks(range(len(order)), [style.label(o) for o in order], fontsize=15)
        ax.tick_params(length=0, axis="y")
        ax.tick_params(axis="x", labelsize=13)
        ax.invert_yaxis()
        ax.set_xlim(
            min(low for _, low, _ in stats.values()) - 0.02,
            max(h for *_, h in stats.values()) + 0.045,
        )
        ax.set_xlabel(
            f"AUROC difference, {style.inline(reference)} minus method\n"
            f"paired over {len(wide)} subjects, 95% CI",
            fontsize=15,
        )
    return figure


def channel_boxes(per_subject: pd.DataFrame, accent: str = "model"):
    """Slide: the channel test of ADR 0015, one dot per subject, AUROC beside average precision.

    `per_subject` is `surgery-channel-per-subject.csv`.
    """
    wide = {k: per_subject.pivot(index="subject", columns="method", values=k)
            for k in ("auroc", "average_precision")}  # fmt: skip
    order = list(wide["auroc"].mean().sort_values(ascending=False).index)
    subjects = len(wide["auroc"])
    chance_ap = per_subject.groupby("subject")["positive_share"].first().mean()
    panels = [("auroc", "AUROC", 0.5), ("average_precision", "Average precision", chance_ap)]
    colours = [style.ACCENT if m == accent else style.OTHER for m in order]
    names = [style.label(m).replace("(region + ", "(region +\n") for m in order]
    with style.context():
        figure, axes = plt.subplots(1, 2, figsize=SLIDE)
        figure.subplots_adjust(left=0.07, right=0.99, top=0.95, bottom=0.2, wspace=0.2)
        for ax, (metric, name, chance) in zip(axes, panels, strict=True):
            values = [wide[metric][m].to_numpy() for m in order]
            _box_and_dots(ax, values, colours, size=30)
            for at, data in enumerate(values):
                ax.text(at, 1.05, f"{data.mean():.2f}", ha="center", fontsize=17, fontweight="bold")
            ax.axhline(chance, color=style.MUTED, linewidth=1, linestyle=":")
            ax.text(len(order) - 0.45, chance - 0.015, f"chance {chance:.2f}", ha="right",
                    va="top", fontsize=11, color=style.MUTED)  # fmt: skip
            ax.set_xticks(range(len(order)), names, fontsize=11)
            ax.tick_params(length=0, axis="x")
            ax.tick_params(axis="y", labelsize=12)
            ax.set_ylim(0, 1.1)
            ax.set_ylabel(f"{name}, one dot per subject", fontsize=14)
        figure.supxlabel(
            f"Onset contacts against contacts left in place, {subjects} seizure-free subjects. "
            "Diamond: mean (shown above). Line: median.",
            fontsize=13,
            color=style.MUTED,
            y=0.035,
        )
    return figure


def subgroup_table(
    results: pd.DataFrame,
    patients: pd.DataFrame,
    groups: dict[str, str],
    others: Sequence[str],
    reference: str = "model",
) -> pd.DataFrame:
    """Mean paired difference and 95% interval per subgroup.

    `groups` maps a column of `patients` to the heading shown for it.
    """
    wide = per_patient_auroc(results)
    info = patients.set_index("subject").reindex(wide.index)
    parts = [("All", "All subjects", wide.index)]
    for column, heading in groups.items():
        for value, rows in info.groupby(column):
            parts.append((heading, str(value), rows.index))
    out = []
    for heading, value, subjects in parts:
        for other in others:
            diff = (wide.loc[subjects, reference] - wide.loc[subjects, other]).dropna()
            mean, low, high = metrics.bootstrap_mean(diff.to_numpy())
            out.append((heading, value, other, len(diff), mean, low, high))
    columns = ["group", "value", "other", "patients", "mean", "low", "high"]
    return pd.DataFrame(out, columns=columns)


def subgroup_forest(table: pd.DataFrame):
    """One panel per comparison, one row per subgroup; filled if the interval excludes zero."""
    others = list(dict.fromkeys(table["other"]))
    rows = list(dict.fromkeys(zip(table["group"], table["value"], strict=True)))
    y, position, last = [], 0.0, None
    for group, _ in rows:
        position += 0.6 if last is not None and group != last else 0.0
        y.append(position)
        position, last = position + 1.0, group
    with style.context():
        figure, axes = plt.subplots(
            1, len(others), sharex=True, sharey=True, figsize=(3 * len(others) + 2, 0.45 * position)
        )
        for ax, other in zip(np.atleast_1d(axes), others, strict=True):
            part = table[table["other"] == other].set_index(["group", "value"])
            ax.axvline(0, color=style.INK, linewidth=1)
            for at, row in zip(y, rows, strict=True):
                r = part.loc[row]
                clear = r["low"] > 0 or r["high"] < 0
                ax.plot([r["low"], r["high"]], [at, at], color=style.ACCENT, linewidth=2)
                ax.scatter(
                    r["mean"],
                    at,
                    s=40,
                    zorder=3,
                    color=style.ACCENT if clear else style.SURFACE,
                    edgecolors=style.ACCENT,
                )
            ax.set_xlabel("minus " + style.inline(other), fontsize=9)
            ax.grid(axis="x", color=style.GRID)
        counts = table[table["other"] == others[0]].set_index(["group", "value"])["patients"]
        first = np.atleast_1d(axes)[0]
        first.set_yticks(
            y,
            [
                f"{v.title() if v.isupper() and len(v) > 4 else v}  (n={counts[(g, v)]})"
                for g, v in rows
            ],
        )
        first.invert_yaxis()
        figure.supxlabel("AUROC difference, Universal Brain Model minus method (95% CI)", y=-0.09)
    return figure


BIG = {
    "font.size": 17,
    "axes.labelsize": 17,
    "xtick.labelsize": 16,
    "ytick.labelsize": 16,
    "legend.fontsize": 15,
}  # fmt: skip  (read on a phone)
# method: (legend entry, colour, line, marker)
_SERIES = {
    "model": ("Universal Brain Model", style.ACCENT, "-", "o"),
    "conventional": ("Combined baseline", style.OTHER, "-", "s"),
    "null_conrad": ("Spatial null (no EEG)", style.MUTED, "--", "^"),
}
# what "all" (size 0) means for a classifier trained and scored on the same cohort
_ALL_SIZES = {"children": 127, "adults": 45}
_YLABEL = "AUROC: onset-zone contacts\nvs contacts left in place"


def _curve_panel(ax, summary: pd.DataFrame, cohort: str) -> None:
    here = summary[(summary["trained"] == cohort) & (summary["scored"] == cohort)]
    ticks = [10, 20, 56, 127] if cohort == "children" else [10, 20, 45]
    for side, (method, (name, colour, line, marker)) in zip((1, 0, -1), _SERIES.items(),
                                                            strict=True):  # fmt: skip
        part = here[here["method"] == method].copy()
        part["x"] = part["size"].replace(0, _ALL_SIZES[cohort])
        part = part.sort_values("x")
        errors = [part["mean"] - part["low"], part["high"] - part["mean"]]
        ax.errorbar(
            part["x"] * 1.035**side, part["mean"], errors, label=name, color=colour,
            linestyle=line, marker=marker, linewidth=2.5, markersize=10, capsize=4,
        )  # fmt: skip
    (spikes,) = here[here["method"] == "spikes"].itertuples()
    ax.axhspan(spikes.low, spikes.high, color=style.INK, alpha=0.07, linewidth=0)
    ax.axhline(spikes.mean, color=style.INK, linestyle=":", linewidth=2.5,
               label="Spike rate (no training)")  # fmt: skip
    ax.set_title(cohort.capitalize(), loc="left", fontweight="bold")
    ax.set_xscale("log")
    ax.set_xticks(ticks, [str(t) for t in ticks])
    ax.minorticks_off()
    ax.set_ylim(0.5, 0.95)
    ax.set_yticks([0.5, 0.6, 0.7, 0.8, 0.9])
    ax.grid(axis="y", color=style.GRID, linewidth=0.8)


def learning_curves(summary: pd.DataFrame):
    """AUROC by number of training subjects, trained and scored within each cohort."""
    with style.context(), plt.rc_context(BIG):
        figure, axes = plt.subplots(2, 1, figsize=(8, 11.5), sharex=True, layout="constrained")
        for ax, cohort in zip(axes, _ALL_SIZES, strict=True):
            _curve_panel(ax, summary, cohort)
            ax.tick_params(labelbottom=True)
        axes[1].set_xticks([10, 20, 45, 56, 127], ["10", "20", "45", "56", "127"])
        axes[0].set_xticks([10, 20, 56, 127], ["10", "20", "56", "127"])
        axes[1].set_xlabel("Subjects trained on")
        figure.supylabel("AUROC: onset-zone contacts vs contacts left in place", fontsize=17)
        figure.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncol=2,
                      frameon=False)  # fmt: skip
    return figure


_NAMES = {
    "spikes": "Spike rate",
    "conventional": "Combined\nbaseline",
    "model": "Universal Brain\nModel",
    "null_conrad": "Spatial null\n(no EEG)",
}


def _dot_panel(ax, rows: pd.DataFrame, order: list[str]) -> None:
    """One dot and 95% interval per method, first method on top; `rows` is indexed by method."""
    for y, method in enumerate(reversed(order)):
        r = rows.loc[method]
        colour = style.ACCENT if method == "model" else style.OTHER
        ax.errorbar(r["mean"], y, xerr=[[r["mean"] - r["low"]], [r["high"] - r["mean"]]],
                    marker="o", markersize=13, color=colour, capsize=5, linewidth=2.5)  # fmt: skip
        ax.text(r["mean"], y + 0.22, f"{r['mean']:.2f}", ha="center", color=style.INK)
    ax.set_yticks(range(len(order)), [_NAMES[m] for m in reversed(order)])
    ax.set_ylim(-0.4, len(order) - 0.4)
    ax.set_xlim(0.5, 0.95)
    ax.set_xticks([0.5, 0.7, 0.9])
    ax.grid(axis="x", color=style.GRID, linewidth=0.8)


def transfer_dots(summary: pd.DataFrame):
    """Classifiers trained on adults, scored on children."""
    rows = summary[(summary["test"] == "channel") & (summary["site"] == "all")
                   & (summary["metric"] == "auroc")].set_index("method")  # fmt: skip
    order = ["spikes", "conventional", "model", "null_conrad"]
    with style.context(), plt.rc_context(BIG):
        figure, ax = plt.subplots(figsize=(8, 1.5 + len(order)))
        _dot_panel(ax, rows, order)
        ax.set_xlabel("AUROC in children, trained on adults\n(0.5 is chance)")
        figure.tight_layout()
    return figure


def headline_dots(summary: pd.DataFrame):
    """Trained and scored within each cohort, with every subject available for training."""
    order = ["model", "spikes", "null_conrad"]
    with style.context(), plt.rc_context(BIG):
        figure, axes = plt.subplots(2, 1, figsize=(8, 8), sharex=True, layout="constrained")
        for ax, cohort in zip(axes, _ALL_SIZES, strict=True):
            rows = summary[(summary["trained"] == cohort) & (summary["scored"] == cohort)
                           & (summary["size"] == 0)].set_index("method")  # fmt: skip
            _dot_panel(ax, rows, order)
            ax.set_title(cohort.capitalize(), loc="left", fontweight="bold")
        axes[1].set_xlabel("AUROC (0.5 is chance)")
    return figure
