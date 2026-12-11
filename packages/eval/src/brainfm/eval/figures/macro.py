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


# (panel, trained on, method, legend entry, colour, line, filled, side)
_CURVES = (
    ("children", "children", "model", "Universal Brain Model", style.ACCENT, "-", True, 1),
    ("children", "adults", "model", "Universal Brain Model, trained on adults", style.ACCENT,
     "--", False, -1),
    ("children", "children", "conventional", "Combined baseline", style.OTHER, "-", True, 0),
    ("adults", "adults", "model", None, style.ACCENT, "-", True, 1),
    ("adults", "adults", "conventional", None, style.OTHER, "-", True, 0),
)  # fmt: skip
_PANELS = {
    "children": ("Children", "AUROC: onset-zone contacts\nvs contacts left in place"),
    "adults": ("Adults", "AUROC: onset-zone contacts\nvs all other contacts"),
}
# what "all" (size 0) means for each (trained on, scored on)
_ALL_SIZES = {("children", "children"): 127, ("adults", "children"): 56, ("adults", "adults"): 45}


def learning_curves(summary: pd.DataFrame):
    """AUROC by number of training subjects, and the model's lead over spike rate beneath.

    `summary` is `learning-curve-summary.csv`. Bars are 95% intervals over scored subjects.
    """
    table = summary.copy()
    table["x"] = [
        _ALL_SIZES[(r.trained, r.scored)] if r.size_ == 0 else r.size_
        for r in table.rename(columns={"size": "size_"}).itertuples()
    ]
    with style.context():
        figure, grid = plt.subplots(
            2, 2, figsize=(11, 7), sharex="col", sharey="row",
            gridspec_kw={"height_ratios": [2.6, 1], "width_ratios": [1.4, 1]},
        )  # fmt: skip
        for column, (panel, (title, ylabel)) in enumerate(_PANELS.items()):
            top, bottom = grid[0, column], grid[1, column]
            here = table[table["scored"] == panel]
            for where, trained, method, name, colour, line, filled, side in _CURVES:
                if where != panel:
                    continue
                look = {
                    "color": colour, "linestyle": line, "linewidth": 2, "marker": "o",
                    "markersize": 7, "markerfacecolor": colour if filled else style.SURFACE,
                    "capsize": 3, "elinewidth": 1.2,
                }  # fmt: skip
                axes = [(top, method)] + ([(bottom, "model - spikes")] if method == "model" else [])
                for ax, key in axes:
                    part = here[(here["trained"] == trained) & (here["method"] == key)]
                    part = part.sort_values("x")
                    errors = [part["mean"] - part["low"], part["high"] - part["mean"]]
                    # a small sideways step so that intervals at one size stay readable
                    ax.errorbar(part["x"] * 1.035**side, part["mean"], errors, label=name, **look)
            (spikes,) = here[here["method"] == "spikes"].itertuples()
            top.axhline(spikes.mean, color=style.INK, linestyle=":", linewidth=1.8)
            edge = 175 if panel == "children" else 62
            top.errorbar(
                edge, spikes.mean, [[spikes.mean - spikes.low], [spikes.high - spikes.mean]],
                color=style.INK, marker="s", markersize=6, capsize=3, linestyle=":",
                label="Spike rate (no training)",
            )  # fmt: skip
            bottom.axhline(0, color=style.INK, linestyle=":", linewidth=1.8)
            ticks = [10, 20, 56, 127] if panel == "children" else [10, 20, 45]
            bottom.set_xscale("log")
            bottom.set_xticks(ticks, [str(t) for t in ticks])
            bottom.minorticks_off()
            bottom.set_xlabel("Subjects trained on")
            top.set_title(title)
            top.set_ylabel(ylabel)
            top.yaxis.label.set_visible(True)
            top.tick_params(labelleft=True)
            for ax in (top, bottom):
                ax.grid(axis="y", color=style.GRID, linewidth=0.8)
        grid[1, 0].set_ylabel("Model minus\nspike rate (AUROC)")
        figure.legend(*grid[0, 0].get_legend_handles_labels(), loc="lower center", ncol=4,
                      frameon=False, bbox_to_anchor=(0.5, -0.04))  # fmt: skip
        figure.tight_layout()
    return figure
