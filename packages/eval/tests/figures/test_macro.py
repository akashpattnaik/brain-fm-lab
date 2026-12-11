import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from brainfm.eval.figures import macro


def make_results():
    rows = [
        {
            "pooling": "all",
            "model": m,
            "subject": f"s{p}",
            "repeat": r,
            "auroc": base + 0.01 * p + e,
        }
        for m, base in (("model", 0.7), ("spikes", 0.6))
        for p in range(6)
        for r, e in enumerate((-0.01, 0.01))
    ]
    return pd.DataFrame(rows)


def test_a_patients_value_is_the_mean_over_repeats():
    wide = macro.per_patient_auroc(make_results())
    assert wide.loc["s2", "model"] == pytest.approx(0.72)


def test_subgroup_differences_are_paired_within_patient():
    patients = pd.DataFrame({"subject": [f"s{p}" for p in range(6)], "implant": ["A", "B"] * 3})
    table = macro.subgroup_table(make_results(), patients, {"implant": "Electrodes"}, ["spikes"])
    assert list(table["patients"]) == [6, 3, 3]
    assert np.allclose(table["mean"], 0.1)


def test_figures_have_one_position_per_method():
    results = make_results()
    patients = pd.DataFrame({"subject": [f"s{p}" for p in range(6)], "implant": ["A", "B"] * 3})
    table = macro.subgroup_table(results, patients, {"implant": "Electrodes"}, ["spikes"])
    boxes = macro.marker_boxes(results, ["spikes", "model"])
    assert [t.get_text() for t in boxes.axes[0].get_xticklabels()][0] == "Universal Brain\nModel"
    assert len(macro.paired_differences(results, ["spikes"]).axes[0].get_xticks()) == 1
    assert len(macro.subgroup_forest(table).axes) == 1
    plt.close("all")


def test_slides_are_sixteen_by_nine():
    for figure in (
        macro.bar_means(make_results(), ["model", "spikes"]),
        macro.lead_bars(make_results(), ["spikes"]),
    ):
        width, height = figure.get_size_inches()
        assert width / height == pytest.approx(16 / 9, abs=0.01)
    plt.close("all")


def test_group_figures_carry_no_titles():
    results = make_results()
    for figure in (
        macro.bar_means(results, ["model", "spikes"]),
        macro.lead_bars(results, ["spikes"]),
        macro.marker_boxes(results, ["model", "spikes"]),
        macro.paired_differences(results, ["spikes"]),
    ):
        assert all(not a.get_title(loc=loc) for a in figure.axes for loc in ("left", "center"))
        assert figure.axes[0].get_ylabel() or figure.axes[0].get_xlabel()
    plt.close("all")


def test_learning_curve_shows_the_three_methods_and_spike_rate():
    rows = [("adults", "adults", size, m, 0.8, 0.7, 0.9)
            for size in (10, 0) for m in ("model", "conventional", "null_conrad")]  # fmt: skip
    rows.append(("adults", "adults", 0, "spikes", 0.75, 0.7, 0.8))
    columns = ["trained", "scored", "size", "method", "mean", "low", "high"]
    figure = macro.learning_curve(pd.DataFrame(rows, columns=columns), "adults")
    names = [t.get_text() for t in figure.legends[0].get_texts()]
    assert len(names) == 4 and "Spatial null (no EEG)" in names
    plt.close(figure)


def test_transfer_dots_has_one_row_per_method():
    methods = ["spikes", "conventional", "model", "null_conrad"]
    rows = [("channel", "all", m, "auroc", 0.7, 0.6, 0.8) for m in methods]
    columns = ["test", "site", "method", "metric", "mean", "low", "high"]
    figure = macro.transfer_dots(pd.DataFrame(rows, columns=columns))
    assert len(figure.axes[0].get_yticklabels()) == 4
    plt.close(figure)


def test_headline_dots_uses_the_full_training_set():
    methods = ["model", "spikes", "null_conrad"]
    rows = [("adults", "adults", size, m, 0.7, 0.6, 0.8) for size in (10, 0) for m in methods]
    columns = ["trained", "scored", "size", "method", "mean", "low", "high"]
    figure = macro.headline_dots(pd.DataFrame(rows, columns=columns), "adults")
    assert len(figure.axes[0].get_yticklabels()) == 3
    plt.close(figure)
