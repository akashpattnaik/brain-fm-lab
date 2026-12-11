import importlib.util

import numpy as np
import pandas as pd


def load(root):
    path = root / "scripts/score_pediatric.py"
    spec = importlib.util.spec_from_file_location("score_pediatric", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_both_tests_run_and_unknown_labels_are_not_counted_as_spared(pytestconfig):
    script = load(pytestconfig.rootpath)
    rng = np.random.default_rng(0)
    contacts, subjects = [], []
    for i in range(12):
        soz = np.arange(10) < 2
        rows = pd.DataFrame({"subject": f"s{i}", "soz": soz, "soz_known": True,
                             "resected": np.arange(10) < 3, "resected_known": np.arange(10) < 9})  # fmt: skip
        contacts.append(rows.assign(**{m: rng.uniform(size=10) for m in script.METHODS}))
        subjects.append({"subject": f"s{i}", "site": "UCLA" if i % 2 else "Detroit",
                         "seizure_free": int(i < 8), "channel_test": i < 8, "outcome_test": True})  # fmt: skip
    summary, per = script.analyse(pd.concat(contacts), pd.DataFrame(subjects), n=50)
    assert set(per["subject"]) == {f"s{i}" for i in range(8)}
    # 2 onset and 6 spared contacts: one resected non-onset and one unknown are left out
    assert per["positive_share"].unique().tolist() == [0.25]
    assert set(summary["test"]) == {"channel", "outcome"}
    assert {"all", "Detroit", "UCLA"} == set(summary["site"])
    assert "model@blank_position - signal" in set(summary["method"])
