import sys

import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def module(load_script, pytestconfig):
    sys.path.insert(0, str(pytestconfig.rootpath / "scripts"))  # it imports the scripts beside it
    return load_script("residual_map")


def test_gain_is_positive_when_the_model_is_closer_to_the_clinicians(module):
    frame = pd.DataFrame(
        {
            "soz": [True, True, False, False],
            "model": [0.9, 0.2, 0.1, 0.8],
            "null_conrad": [0.5, 0.6, 0.4, 0.3],
        }
    )
    assert module.add_gain(frame)["gain"].round(2).tolist() == [0.4, -0.4, 0.3, -0.5]


def test_smooth_counts_subjects_near_each_vertex_and_averages_their_gain(module):
    contacts = pd.DataFrame(
        {
            "subject": ["a", "a", "b"],
            "x": [0.0, 0.0, 0.0],  # metres
            "y": [0.0, 0.0, 0.0],
            "z": [0.0, 0.0, 0.0],
            "gain": [0.2, 0.2, 0.5],
        }
    )
    vertices = np.array([[0.0, 0.0, 0.0], [500.0, 0.0, 0.0]])
    value, count = module.smooth(contacts, vertices)
    assert count.tolist() == [2, 0]
    assert value[0] == pytest.approx(0.3)
    assert np.isnan(value[1])
