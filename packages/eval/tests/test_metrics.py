import numpy as np
import pandas as pd
import pytest
from brainfm.eval import metrics


def test_per_patient_skips_single_class_patients():
    frame = pd.DataFrame({"subject": ["a", "a", "b", "b"], "soz": [True, False, False, False]})
    table = metrics.per_patient(frame, np.array([2.0, 1.0, 0.0, 0.0]), "soz")
    assert table[["subject", "auroc", "prevalence"]].values.tolist() == [["a", 1.0, 0.5]]


def test_bootstrap_interval_brackets_the_mean():
    mean, low, high = metrics.bootstrap_mean(np.array([0.1, 0.2, 0.3, 0.4]), 500)
    assert mean == pytest.approx(0.25)
    assert low < mean < high


def test_detectable_gain():
    assert metrics.smallest_detectable_gain([0.0, 0.2] * 8) == pytest.approx(0.0723, abs=1e-3)
