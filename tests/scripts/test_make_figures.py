import importlib.util

import numpy as np
import pandas as pd


def load(root):
    spec = importlib.util.spec_from_file_location("make_figures", root / "scripts/make_figures.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_make_writes_group_figures_and_one_map_per_case(tmp_path, pytestconfig):
    script = load(pytestconfig.rootpath)
    rng = np.random.default_rng(0)
    subjects = [f"s{i}" for i in range(8)]
    results = pd.DataFrame(
        [
            {"pooling": "all", "model": m, "subject": s, "repeat": 0, "auroc": rng.uniform()}
            for m in script.MODELS
            for s in subjects
        ]
    )
    patients = pd.DataFrame(
        {
            "subject": subjects,
            "implant": ["SEEG", "ECOG"] * 4,
            "outcome": ["S", "F"] * 4,
            "lesion_status": "LESIONAL",
        }
    )
    scores = pd.DataFrame(
        [
            {"subject": s, "x": 0.01 * i, "y": 0.0, "z": 0.0, "soz": i == 0}
            | {m: rng.uniform() for m in script.MAPS}
            for s in subjects
            for i in range(4)
        ]
    )
    corners = np.array([[x, y, z] for x in (-60, 60) for y in (-60, 60) for z in (-60, 60)])
    surface = [(corners.astype(float), np.array([[0, 1, 2], [4, 6, 5]]))]
    written = script.make(results, patients, scores, tmp_path, script.MODELS, surface=surface)
    assert len(written) == 5 + 5
    assert all(p.exists() for p in written)
    assert (tmp_path / "subgroups.csv").exists()


def test_channel_slide_is_drawn_from_the_summary_table(tmp_path, pytestconfig):
    script = load(pytestconfig.rootpath)
    rows = [
        {
            "analysis": "main",
            "test": "channel",
            "method": m,
            "metric": k,
            "subjects": 2,
            "mean": 0.7,
            "low": 0.6,
            "high": 0.8,
        }
        for m in ("model", "signal")
        for k in ("auroc", "average_precision")
    ]
    contacts = pd.DataFrame(
        {
            "subject": ["a"] * 4 + ["b"] * 4,
            "soz": [True, False, False, False] * 2,
            "resected": [True, False, False, False] * 2,
        }
    )
    patients = pd.DataFrame({"subject": ["a", "b"], "outcome": ["S", "S"]})
    path = script.channel_slide(pd.DataFrame(rows), contacts, patients, tmp_path)
    assert path.stat().st_size > 0
