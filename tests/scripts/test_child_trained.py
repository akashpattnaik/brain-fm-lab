import numpy as np
import pandas as pd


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
