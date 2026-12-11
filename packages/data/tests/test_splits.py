import json

import numpy as np
import pandas as pd
from brainfm.data.splits import make_manifest, write_manifest

PATIENTS = pd.DataFrame(
    {
        "subject": [f"s{i}" for i in range(12)],
        "implant": ["SEEG", "ECOG"] * 6,
        "n_included": [10] * 12,
        "n_soz_included": [0] + [2] * 11,
    }
)


def test_manifest_is_patient_wise_and_deterministic():
    first = make_manifest(PATIENTS, "soz", 5, 3, seed=0)
    assert first == make_manifest(PATIENTS, "soz", 5, 3, seed=0)
    assert first != make_manifest(PATIENTS, "soz", 5, 3, seed=1)
    assert set(first["excluded"]) == {"s0"}
    assert len(first["patients"]) == 11
    folds = np.array([p["folds"] for p in first["patients"].values()])
    assert folds.shape == (11, 3)
    for repeat in folds.T:
        assert set(repeat) == set(range(5))
        assert np.bincount(repeat).max() - np.bincount(repeat).min() <= 1
    assert not (folds[:, 0] == folds[:, 1]).all()


def test_manifest_round_trips(tmp_path):
    manifest = make_manifest(PATIENTS, "soz", 5, 3, seed=0)
    write_manifest(manifest, tmp_path / "splits" / "m.json")
    assert json.loads((tmp_path / "splits" / "m.json").read_text()) == manifest
