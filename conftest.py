"""Fixtures shared by package and script tests."""

import mne
import numpy as np
import pytest

BIDS_NAMES = ["A1", "A2", "A3", "EKG"]


def _write_patient(root, subject, runs):
    """A tiny BIDS patient; `runs` holds (status, status_description) per channel."""
    d = root / subject / "ses-presurgery" / "ieeg"
    d.mkdir(parents=True)
    xyz = ["10\t0\t0", "20\t0\t0", "n/a\tn/a\tn/a", "n/a\tn/a\tn/a"]
    rows = [f"{n}\t{p}" for n, p in zip(BIDS_NAMES, xyz, strict=True)]
    (d / f"{subject}_acq-seeg_electrodes.tsv").write_text(
        "\ufeffname\tx\ty\tz\n" + "\n".join(rows) + "\n", encoding="utf-8"
    )
    for i, channels in enumerate(runs, 1):
        stem = f"{subject}_task-interictal_acq-seeg_run-0{i}"
        lines = [f"{n}\t{s}\t{d_}" for n, (s, d_) in zip(BIDS_NAMES, channels, strict=True)]
        (d / f"{stem}_channels.tsv").write_text(
            "name\tstatus\tstatus_description\n" + "\n".join(lines) + "\n"
        )
        info = mne.create_info(BIDS_NAMES, 256, "seeg")
        data = np.random.default_rng(i).normal(0, 1e-5, (len(BIDS_NAMES), 512))
        mne.export.export_raw(
            d / f"{stem}_ieeg.edf", mne.io.RawArray(data, info, verbose="error"), verbose="error"
        )


@pytest.fixture
def bids_root(tmp_path):
    """One patient, two runs; the participant ID has the trailing space seen in HUP."""
    root = tmp_path / "bids"
    root.mkdir()
    good, bad = ("good", "n/a"), ("bad", "n/a")
    _write_patient(
        root,
        "sub-X",
        [
            [("good", "resect,soz"), good, ("bad", "soz"), bad],
            [("good", "resect"), bad, ("bad", "soz"), bad],
        ],
    )
    (root / "participants.tsv").write_text("participant_id\timplant\nsub-X \tSEEG\n")
    return root
