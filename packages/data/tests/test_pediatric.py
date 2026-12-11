import hashlib
import subprocess

import mne
import numpy as np
import pandas as pd
import pytest
from brainfm.data import pediatric


def write_subject(root, names=("POL G1", "POL G2", "POL G3", "POL G4")):
    folder = root / "sub-x" / "ses-01" / "ieeg"
    folder.mkdir(parents=True)
    pd.DataFrame(
        {
            "name": names,
            "type": "ECOG",
            "status": "good",
            "soz": ["1", "0", "n/a", "0"],
            "resection": ["1", "0", "0", "n/a"],
            "bad": ["0", "0", "0", "1"],
        }
    ).to_csv(folder / "s_channels.tsv", sep="\t", index=False)
    pd.DataFrame({"name": ["G1", "G2", "G3", "G4"], "x": "10", "y": "20", "z": "n/a"}).assign(
        z=["30", "31", "n/a", "33"]
    ).to_csv(folder.parent / "s_electrodes.tsv", sep="\t", index=False)


def test_contacts_are_matched_converted_and_flagged(tmp_path):
    write_subject(tmp_path)
    table = pediatric.contact_table(tmp_path, "sub-x")
    assert list(table["included"]) == [True, True, False, False]  # no position, then bad
    assert table.loc[0, ["x", "y", "z"]].tolist() == pytest.approx([0.01, 0.02, 0.03])
    assert list(table["soz_known"]) == [True, True, False, True]
    assert list(table["resected_known"]) == [True, True, True, False]
    assert not table["bipolar"].any()


def test_download_is_checked_against_the_annex_key(tmp_path):
    source = tmp_path / "a.edf"
    source.write_bytes(b"signal")
    digest = hashlib.sha256(b"signal").hexdigest()
    out = pediatric.download(source.as_uri(), tmp_path / "d" / "a.edf", 6, "sha256", digest)
    assert out.read_bytes() == b"signal"
    with pytest.raises(ValueError, match="does not match"):
        pediatric.download(source.as_uri(), tmp_path / "d" / "b.edf", 6, "sha256", "0" * 64)
    assert not (tmp_path / "d" / "b.edf").exists()


def test_edf_path_and_key_come_from_the_repository(tmp_path):
    folder = tmp_path / "sub-x" / "ses-01" / "ieeg"
    folder.mkdir(parents=True)
    key = "SHA256E-s42--" + "a" * 64 + ".edf"
    (folder / "sub-x_ieeg.edf").symlink_to(f"../../../.git/annex/objects/{key}/{key}")
    git = ["git", "-C", str(tmp_path), "-c", "user.name=t", "-c", "user.email=t@t"]
    for command in (["init", "-q"], ["add", "."], ["commit", "-qm", "x"]):
        subprocess.run(git + command, check=True)
    path = pediatric.edf_path(tmp_path, "sub-x")
    assert path == "sub-x/ses-01/ieeg/sub-x_ieeg.edf"
    assert pediatric.annex_key(tmp_path, path) == (42, "sha256", "a" * 64)


def test_recording_is_cut_to_included_contacts_and_average_referenced(tmp_path, monkeypatch):
    write_subject(tmp_path)
    contacts = pediatric.contact_table(tmp_path, "sub-x")
    info = mne.create_info(list(contacts["contact"]), 100.0, "ecog")
    fake = mne.io.RawArray(np.arange(400.0).reshape(4, 100) * 1e-6, info, verbose="error")
    monkeypatch.setattr(mne.io, "read_raw_edf", lambda *a, **k: fake)
    raw = pediatric.load_recording(tmp_path / "a.edf", contacts)
    assert raw.ch_names == ["POL G1", "POL G2"]
    assert np.allclose(raw.get_data().sum(axis=0), 0)


def test_segments_cover_the_first_ten_minutes_and_cut_between_windows():
    assert pediatric.segments(100 * 100, 100.0) == [(0, 10000)]  # short: all of it
    assert pediatric.segments(500 * 100, 100.0) == [(0, 30400), (30400, 50000)]
    long = pediatric.segments(5000 * 100, 100.0)
    assert long == [(0, 30400), (30400, 60800)]  # 76 windows, then stop


def test_signal_stretches_drop_blank_windows_without_splicing():
    data = np.random.default_rng(0).normal(0, 1e-5, (2, 8 * 100 * 5 + 50))
    assert pediatric.signal_stretches(data, 100.0) == [(0, 4050)]  # nothing blank
    data[:, 800:2400] = 0.0
    assert pediatric.signal_stretches(data, 100.0) == [(0, 800), (2400, 4050)]
    data[0, 800:1600] = np.linspace(0, 1e-5, 800)  # one live channel keeps the window
    assert pediatric.signal_stretches(data, 100.0) == [(0, 1600), (2400, 4050)]
    data[:, 900:1000] = 0.0  # one blank second drops it
    assert pediatric.signal_stretches(data, 100.0) == [(0, 800), (2400, 4050)]
    data[:, :] = 0.0
    assert pediatric.signal_stretches(data, 100.0) == []
