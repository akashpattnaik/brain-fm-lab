import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from brainfm.eval.figures import brain


def cube():
    """A stand-in surface, so tests need no download."""
    corners = np.array([[x, y, z] for x in (-60, 60) for y in (-60, 60) for z in (-60, 60)])
    return [(corners.astype(float), np.array([[0, 1, 2], [1, 3, 2], [4, 6, 5], [5, 6, 7]]))]


def test_side_view_faces_the_onset_hemisphere():
    xyz = np.array([[-30.0, 0, 0], [30.0, 0, 0], [31.0, 0, 0]])
    assert brain.side_of_onset(xyz, np.array([True, False, False])) == "left"
    assert brain.side_of_onset(xyz, np.array([False, True, True])) == "right"


def test_contacts_are_projected_onto_the_rendered_brain():
    image = brain.render(cube(), "right", size=200)  # a face of the cube is towards us
    assert image.shape[2] == 3 and image.min() < 250 and image.max() == 255
    at = brain.project(cube(), np.array([[0.0, 0, 0], [46.5, 46.5, 0]]), "top", image.shape)
    assert at[0] == pytest.approx([100, 85])
    assert at[1] == pytest.approx([100 + 46.5 * 170 / 186, 85 - 46.5 * 170 / 186])
    side = brain.project(cube(), np.array([[0.0, 46.5, 0]]), "right", image.shape)
    assert side[0, 0] > 100  # the front of the head is on the right in a right-sided view


def test_percentile_rank_runs_from_zero_to_one():
    assert list(brain.percentile_rank([5.0, -1.0, 2.0])) == [1.0, 0.0, 0.5]


def test_top_picks_are_the_highest_scores():
    assert list(brain.top_picks([0.2, 0.9, 0.1, 0.5], 2)) == [False, True, False, True]
    assert not brain.top_picks([0.2, 0.9], 0).any()


def test_cases_are_distinct_and_follow_the_stated_rule():
    auroc = pd.DataFrame(
        {"model": np.linspace(0.1, 1.0, 20), "spikes": 0.5}, index=[f"s{i}" for i in range(20)]
    )
    cases = brain.choose_patients(auroc).set_index("case")["subject"]
    assert cases.is_unique
    assert auroc.loc[cases["works well"], "model"] > auroc.loc[cases["typical"], "model"]
    assert auroc.loc[cases["typical"], "model"] > auroc.loc[cases["works poorly"], "model"]
    assert cases["largest loss to spikes"] == "s0"


def test_patient_figure_titles_report_each_methods_auroc():
    contacts = pd.DataFrame(
        {
            "subject": "s0",
            "x": np.linspace(-0.05, 0.05, 8),
            "y": 0.0,
            "z": np.linspace(0.0, 0.12, 8),
            "soz": [True, True] + [False] * 6,
            "model": np.arange(8)[::-1],
        }
    )
    figure = brain.patient_figure(contacts, "s0", ["model"], surface=cube())
    assert "2 of 2 found, AUROC 1.00" in [t.get_text() for t in figure.texts]
    plt.close(figure)
    with pytest.raises(ValueError, match="no contacts"):
        brain.patient_figure(contacts, "s9", ["model"], surface=cube())
