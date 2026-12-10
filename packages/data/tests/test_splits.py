import json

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
    first = make_manifest(PATIENTS, "soz", 5, seed=0)
    assert first == make_manifest(PATIENTS, "soz", 5, seed=0)
    assert first != make_manifest(PATIENTS, "soz", 5, seed=1)
    assert set(first["excluded"]) == {"s0"}
    assert len(first["patients"]) == 11
    assert {p["inner_fold"] for p in first["patients"].values()} == set(range(5))


def test_manifest_round_trips(tmp_path):
    manifest = make_manifest(PATIENTS, "soz", 5, seed=0)
    write_manifest(manifest, tmp_path / "splits" / "m.json")
    assert json.loads((tmp_path / "splits" / "m.json").read_text()) == manifest
