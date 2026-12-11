import numpy as np
import pandas as pd
import pytest


def test_folds_spread_each_site_evenly(load_script):
    module = load_script("child_trained")
    subjects = [f"sub-Detroit{i:03d}" for i in range(20)] + [f"sub-UCLA{i:02d}" for i in range(10)]
    fold = module.folds_by_site(subjects, seed=1)
    assert sorted(fold) == sorted(subjects)
    for site in ("sub-Det", "sub-UCL"):
        counts = np.bincount([f for s, f in fold.items() if s.startswith(site)], minlength=5)
        assert counts.max() - counts.min() == 0


def test_who_wins_splits_into_thirds_and_correlates_the_difference(load_script):
    module = load_script("child_trained")
    x = np.arange(30.0)
    table = pd.DataFrame({name: x for name in module.FACTORS})
    table["model"], table["spikes"] = 0.5 + x / 100, 0.5
    found = module.who_wins(table).set_index(["factor", "third"])
    assert found.loc[("age", "high"), "subjects"] == 10
    assert np.isclose(found.loc[("age", "low"), "spearman"], 1.0)
    assert found.loc[("age", "high"), "model"] > found.loc[("age", "low"), "model"]


def test_who_wins_leaves_out_a_factor_with_no_spread(load_script):
    module = load_script("child_trained")
    table = pd.DataFrame({name: np.arange(30.0) for name in module.FACTORS})
    table["minutes"] = [5.0] + [10.0] * 29
    table["model"], table["spikes"] = 0.6, 0.5
    assert "minutes" not in set(module.who_wins(table)["factor"])


def test_load_folds_refuses_other_subjects(load_script, tmp_path):
    module = load_script("child_trained")
    (tmp_path / "splits").mkdir()
    (tmp_path / module.SPLITS).write_text('{"k": [{"a": 0, "b": 1}]}')
    assert module.load_folds(tmp_path, "k", ["b", "a"]) == [{"a": 0, "b": 1}]
    with pytest.raises(ValueError, match="does not match"):
        module.load_folds(tmp_path, "k", ["a"])
