import importlib.util

import numpy as np
import pandas as pd
import pytest


def load(root):
    spec = importlib.util.spec_from_file_location(
        "surgery_tests", root / "scripts/surgery_tests.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_sensitivity_analysis_drops_seizure_free_subjects_with_no_onset_contact_removed(
    pytestconfig,
):
    script = load(pytestconfig.rootpath)
    rng = np.random.default_rng(0)
    contacts, patients = [], []
    for p in range(10):
        resected = np.arange(8) >= 4 if p == 0 else np.arange(8) < 3
        rows = pd.DataFrame({"subject": f"s{p}", "soz": np.arange(8) < 2, "resected": resected})
        contacts.append(rows.assign(**{m: rng.uniform(size=8) for m in script.METHODS}))
        patients.append({"subject": f"s{p}", "outcome": "S" if p < 6 else "F"})
    summary = script.analyse(pd.concat(contacts), pd.DataFrame(patients), n=50)
    channel = summary[(summary.test == "channel") & (summary.metric == "auroc")]
    sizes = channel[channel.method == "model"].set_index("analysis")["subjects"]
    assert sizes.to_dict() == {"main": 6, "without_unresected": 5}
    assert set(summary.test) == {"channel", "outcome", "outcome_top"}


def test_check_reproduces_fails_on_a_missing_subject(load_script):
    module = load_script("surgery_tests")
    found = pd.Series({"a": 0.9, "b": 0.8})
    module.check_reproduces(found, found, "model")
    with pytest.raises(ValueError, match="reproduce"):
        module.check_reproduces(found, found[["a"]], "model")
