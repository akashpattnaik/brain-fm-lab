import mne
import numpy as np
import pytest
from brainfm.data import hup
from brainfm.data.splits import make_manifest

NAMES = ["A1", "A2", "A3", "EKG"]


def write_patient(root, subject, runs):
    """A tiny BIDS patient; `runs` holds (status, status_description) per channel."""
    d = root / subject / "ses-presurgery" / "ieeg"
    d.mkdir(parents=True)
    xyz = ["10\t0\t0", "20\t0\t0", "n/a\tn/a\tn/a", "n/a\tn/a\tn/a"]
    rows = [f"{n}\t{p}" for n, p in zip(NAMES, xyz, strict=True)]
    (d / f"{subject}_acq-seeg_electrodes.tsv").write_text(
        "﻿name\tx\ty\tz\n" + "\n".join(rows) + "\n", encoding="utf-8"
    )
    for i, channels in enumerate(runs, 1):
        stem = f"{subject}_task-interictal_acq-seeg_run-0{i}"
        lines = [f"{n}\t{s}\t{d_}" for n, (s, d_) in zip(NAMES, channels, strict=True)]
        (d / f"{stem}_channels.tsv").write_text(
            "name\tstatus\tstatus_description\n" + "\n".join(lines) + "\n"
        )
        info = mne.create_info(NAMES, 256, "seeg")
        data = np.random.default_rng(i).normal(0, 1e-5, (len(NAMES), 512))
        mne.export.export_raw(
            d / f"{stem}_ieeg.edf", mne.io.RawArray(data, info, verbose="error"), verbose="error"
        )


@pytest.fixture
def root(tmp_path):
    good, bad = ("good", "n/a"), ("bad", "n/a")
    write_patient(
        tmp_path,
        "sub-X",
        [
            [("good", "resect,soz"), good, ("bad", "soz"), bad],
            [("good", "resect"), bad, ("bad", "soz"), bad],
        ],
    )
    (tmp_path / "participants.tsv").write_text("participant_id\timplant\nsub-X \tSEEG\n")
    return tmp_path


def test_contacts_combine_runs_and_convert_units(root):
    table = hup.contact_table(root).set_index("contact")
    assert list(table.index) == NAMES
    assert table.loc["A1", ["good", "soz", "resected", "included"]].all()
    assert not table.loc["A2", "good"]  # bad in one run
    assert table.loc["A1", "x"] == pytest.approx(0.01)


def test_patient_counts_report_dropped_soz(root):
    contacts, recordings = hup.contact_table(root), hup.recording_table(root)
    row = hup.patient_table(root, contacts, recordings).iloc[0]
    assert (row["n_included"], row["n_soz_included"], row["n_soz_dropped"]) == (1, 1, 1)
    assert row["n_recordings"] == 2


def test_load_keeps_included_contacts(root):
    edf = hup.interictal_edfs(root)[0]
    raw = hup.load_recording(edf, hup.contact_table(root))
    assert raw.ch_names == ["A1"]


def test_unknown_label_fails():
    with pytest.raises(ValueError):
        hup.parse_labels("seizure")


def test_manifest_is_patient_wise_and_deterministic():
    import pandas as pd

    patients = pd.DataFrame(
        {
            "subject": [f"s{i}" for i in range(12)],
            "implant": ["SEEG", "ECOG"] * 6,
            "n_included": [10] * 12,
            "n_soz_included": [0] + [2] * 11,
        }
    )
    first = make_manifest(patients, "soz", 5, seed=0)
    assert first == make_manifest(patients, "soz", 5, seed=0)
    assert set(first["excluded"]) == {"s0"}
    assert len(first["patients"]) == 11
    assert {p["inner_fold"] for p in first["patients"].values()} == set(range(5))
