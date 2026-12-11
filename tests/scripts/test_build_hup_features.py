import mne
import numpy as np
import pandas as pd


def test_recording_features(load_script):
    module = load_script("build_hup_features")
    data = np.random.default_rng(0).normal(0, 1e-5, (2, 20 * 256))
    raw = mne.io.RawArray(data, mne.create_info(["a", "b"], 256, "seeg"), verbose="error")
    events, bands = module.recording_features(raw, 60.0, 4.5, 8.0)
    assert list(events.columns) == ["channel", "time_s"]
    assert bands.shape == (2, 2, 6) and bands.dtype == np.float32


def test_region_table_covers_included_contacts_only(load_script, monkeypatch):
    module = load_script("build_hup_features")
    monkeypatch.setattr(
        module.regions, "assign", lambda xyz, path: (["other"] * len(xyz), [0.0] * len(xyz))
    )
    contacts = pd.DataFrame(
        {"subject": "s", "contact": ["a", "b"], "x": 0.0, "y": 0.0, "z": 0.0, "included": [1, 0]}
    ).astype({"included": bool})
    assert list(module.region_table(contacts, "unused").contact) == ["a"]
