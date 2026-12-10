import mne
import numpy as np
import pandas as pd
import pytest


def test_leave_one_out_excludes_the_scored_patient(load_script):
    module = load_script("score_spike_detectors")
    rows = [
        {"subject": s, "threshold": t, "rho_all": rho, "detector": "janca"}
        for s, best in [("a", 4.0), ("b", 5.0), ("c", 5.0)]
        for t, rho in [(4.0, 0.9 if best == 4.0 else 0.1), (5.0, 0.9 if best == 5.0 else 0.1)]
    ]
    chosen = module.leave_one_out(pd.DataFrame(rows)).set_index("subject").threshold
    assert chosen["a"] == 5.0


def test_load_references_monopolar_channels(load_script, monkeypatch, tmp_path):
    module = load_script("score_spike_detectors")
    monkeypatch.setattr(module, "BIDS", tmp_path)
    (tmp_path / "sub-01" / "ieeg").mkdir(parents=True)
    (tmp_path / "derivatives").mkdir()
    info = mne.create_info(["A", "B", "C-D"], 256, "seeg")
    data = np.random.default_rng(0).normal(0, 1e-5, (3, 512))
    mne.export.export_raw(
        tmp_path / "sub-01" / "ieeg" / "sub-01_task-sleep_ieeg.edf",
        mne.io.RawArray(data, info, verbose="error"),
        verbose="error",
    )
    (tmp_path / "derivatives" / "sub-01_task-sleep_events_interpretation.tsv").write_text(
        "time_in_sec\tchans\n1.0\tA B\n"
    )
    x, sfreq, names, truth = module.load("sub-01")
    assert np.abs(x[:2].mean(axis=0)).max() < 1e-12
    assert (sfreq, names, list(truth.channel)) == (256, ["A", "B", "C-D"], ["A", "B"])


def test_fetch_rejects_a_changed_archive(load_script, monkeypatch, tmp_path):
    module = load_script("score_spike_detectors")
    monkeypatch.setattr(module, "ROOT", tmp_path)
    (tmp_path / "falach.zip").write_bytes(b"other")
    with pytest.raises(ValueError):
        module.fetch()
