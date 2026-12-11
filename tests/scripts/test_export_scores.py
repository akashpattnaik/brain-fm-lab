import importlib.util

import pandas as pd
import pytest


def load(root):
    spec = importlib.util.spec_from_file_location(
        "export_scores", root / "scripts/export_scores.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_scores_must_reproduce_the_committed_results(pytestconfig):
    script = load(pytestconfig.rootpath)
    committed = pd.DataFrame(
        {"pooling": "all", "model": "m", "subject": ["a", "a", "b"], "auroc": [0.6, 0.8, 0.5]}
    )
    script.check_against(committed, "m", pd.Series({"a": 0.7, "b": 0.5}))
    with pytest.raises(ValueError, match="do not reproduce"):
        script.check_against(committed, "m", pd.Series({"a": 0.9, "b": 0.5}))
    with pytest.raises(ValueError, match="do not reproduce"):
        script.check_against(committed, "m", pd.Series({"c": 0.5}))
