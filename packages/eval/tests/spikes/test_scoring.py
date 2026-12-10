import numpy as np
import pandas as pd
import pytest
from brainfm.eval.spikes.scoring import count_matches, rank_correlation, score


def test_matches_are_one_to_one():
    assert count_matches(np.array([1.0]), np.array([0.95, 1.05]), 0.1) == 1


def test_score_ignores_unannotated_channels():
    truth = pd.DataFrame({"channel": ["a", "a"], "time_s": [1.0, 2.0]})
    found = pd.DataFrame({"channel": ["a", "a", "b"], "time_s": [1.05, 3.0, 1.0]})
    result = score(truth, found)
    assert (result["precision"], result["sensitivity"], result["f1"]) == (0.5, 0.5, 0.5)


def test_rank_correlation_over_channels():
    truth = pd.DataFrame({"channel": ["a", "a", "b"], "time_s": [1.0, 2.0, 3.0]})
    found = pd.DataFrame({"channel": ["a"] * 5 + ["b"] * 2, "time_s": np.arange(7.0)})
    assert rank_correlation(truth, found, ["a", "b", "c"]) == pytest.approx(1.0)
    assert rank_correlation(truth, found.iloc[:0], ["a", "b", "c"]) == 0.0
    assert np.isnan(rank_correlation(truth, found, ["a", "b"]))
