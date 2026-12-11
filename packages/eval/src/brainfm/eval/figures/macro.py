"""Group-level figures from the per-patient result tables.

Every function takes a long table with one row per patient, model and split repeat (the
`*-per-patient.csv` files) and returns a matplotlib figure.
"""

from collections.abc import Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patheffects import withStroke

from brainfm.eval import metrics
from brainfm.eval.figures import style


def per_patient_auroc(results: pd.DataFrame, pooling: str = "all") -> pd.DataFrame:
    """Patients by models; a patient's value is the mean over split repeats."""
    rows = results[results["pooling"] == pooling]
    return rows.groupby(["subject", "model"])["auroc"].mean().unstack()


def _box_and_dots(ax, values: list[np.ndarray], colours: list[str], seed: int = 0) -> None:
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
            s=16,
            color=colour,
            alpha=0.65,
            linewidths=0,
        )
        # the reported numbers are means; the box shows the median
        ax.scatter(i, data.mean(), marker="D", s=44, color=style.INK, zorder=5)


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
        ax.set_ylabel(
            f"AUROC difference per subject\n{style.label(reference).lower()} minus method"
        )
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
            f"AUROC difference, {style.label(reference).lower()} minus method\n"
            f"paired over {len(wide)} subjects, 95% CI",
            fontsize=15,
        )
    return figure


def channel_bars(summary: pd.DataFrame, chance_ap: float, accent: str = "model"):
    """Slide: the channel test of ADR 0015, AUROC and average precision side by side.

    `summary` is `surgery-summary.csv`; `chance_ap` is the mean share of positive contacts.
    """
    rows = summary[(summary["test"] == "channel") & (summary["analysis"] == "main")]
    rows = rows[~rows["method"].str.contains(" - ")].set_index(["metric", "method"])
    order = list(rows.loc["auroc"].sort_values("mean", ascending=False).index)
    subjects = int(rows.loc["auroc", "subjects"].iloc[0])
    panels = [
        ("auroc", "AUROC", 0.5),
        ("average_precision", "Average precision", chance_ap),
    ]
    x = np.arange(len(order))
    with style.context():
        figure, axes = plt.subplots(1, 2, figsize=SLIDE)
        figure.subplots_adjust(left=0.07, right=0.99, top=0.93, bottom=0.2, wspace=0.2)
        for ax, (metric, name, chance) in zip(axes, panels, strict=True):
            part = rows.loc[metric].loc[order]
            mean, low, high = (part[c].to_numpy(float) for c in ("mean", "low", "high"))
            colours = [style.ACCENT if m == accent else style.OTHER for m in order]
            ax.bar(x, mean, width=0.66, color=colours)
            whiskers = ax.errorbar(
                x, mean, [mean - low, high - mean], fmt="none", color=style.INK, capsize=4
            )
            # a white edge keeps the lower half visible on the dark bar
            for artist in (*whiskers[1], *whiskers[2]):
                artist.set_path_effects([withStroke(linewidth=3.5, foreground=style.SURFACE)])
            for at, value, top in zip(x, mean, high, strict=True):
                ax.text(
                    at, top + 0.015, f"{value:.2f}", ha="center", fontsize=17, fontweight="bold"
                )
            ax.axhline(chance, color=style.INK, linewidth=1, linestyle=":")
            ax.text(
                len(order) - 0.5,
                chance + 0.01,
                f"chance {chance:.2f}",
                ha="right",
                fontsize=11,
                bbox={"facecolor": style.SURFACE, "edgecolor": "none", "pad": 1},
            )
            # one word per line, so that neighbouring names cannot collide
            names = [
                style.label(m).replace("(region + density)", "(region +\ndensity)") for m in order
            ]
            names = [
                n.replace("Combined ", "Combined\n").replace("Foundation ", "Foundation\n")
                for n in names
            ]
            ax.set_xticks(x, names, fontsize=11)
            ax.tick_params(length=0, axis="x")
            ax.tick_params(axis="y", labelsize=12)
            ax.set_ylim(0, 1)
            ax.set_ylabel(f"{name}, mean and 95% CI", fontsize=14)
        figure.supxlabel(
            f"Onset contacts against contacts left in place, {subjects} seizure-free subjects",
            fontsize=15,
            color=style.MUTED,
            y=0.04,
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
            ax.set_xlabel("minus " + style.label(other).replace("\n", " ").lower(), fontsize=9)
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
        figure.supxlabel("AUROC difference, foundation model minus method (95% CI)", y=-0.04)
    return figure
