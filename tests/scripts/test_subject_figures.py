import pandas as pd
import pytest


@pytest.fixture
def module(load_script):
    return load_script("subject_figures")


def table():
    rows = []
    for method, values in {"model": [0.9, 0.6, 0.8], "spikes": [0.8, 0.7, 0.8]}.items():
        for subject, auroc in zip("abc", values, strict=True):
            rows.append(("children", "children", 0, method, subject, auroc))
    rows.append(("adults", "children", 0, "model", "z", 0.1))  # trained on adults: ignored
    return pd.DataFrame(rows, columns=["trained", "scored", "size", "method", "subject", "auroc"])


def test_wide_keeps_only_within_cohort_runs_with_every_training_subject(module):
    v = module.wide(table(), "children")
    assert list(v.index) == ["a", "b", "c"]
    assert set(v.columns) == {"model", "spikes"}


def test_wins_counts_strictly_higher_model_scores(module):
    assert module.wins(module.wide(table(), "children")) == (1, 3)
