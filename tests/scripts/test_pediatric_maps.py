import sys

import pandas as pd
import pytest


@pytest.fixture
def module(load_script, pytestconfig):
    sys.path.insert(0, str(pytestconfig.rootpath / "scripts"))  # it imports the scripts beside it
    return load_script("pediatric_maps")


def test_mapped_keeps_onset_and_preserved_contacts_of_tested_subjects(module):
    frame = pd.DataFrame(
        {
            "inside": [True, True, True, False],
            "soz": [True, False, False, True],
            "resected": [True, True, False, False],
            "resected_known": True,
        }
    )
    assert list(module.mapped(frame).index) == [0, 2]


def test_check_refuses_scores_that_drift(module):
    module.check(pd.Series({"a": 0.9}), pd.Series({"a": 0.901, "b": 0.5}))
    with pytest.raises(ValueError, match="reproduce"):
        module.check(pd.Series({"a": 0.9}), pd.Series({"a": 0.8}))


def test_per_subject_all_scores_every_drawn_contact(module):
    contacts = pd.DataFrame({"subject": "a", "soz": [True, False], "m": [2.0, 1.0]})
    assert module.per_subject_all(contacts, "m")["a"] == 1.0
