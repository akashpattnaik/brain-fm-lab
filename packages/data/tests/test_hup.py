import pytest
from brainfm.data import hup


def test_contacts_combine_runs_and_convert_units(bids_root):
    table = hup.contact_table(bids_root).set_index("contact")
    assert list(table.index) == ["A1", "A2", "A3", "EKG"]
    assert table.loc["A1", ["good", "soz", "resected", "included"]].all()
    assert not table.loc["A2", "good"]  # bad in one run
    assert table.loc["A1", "x"] == pytest.approx(0.01)


def test_patient_counts_report_dropped_soz(bids_root):
    contacts, recordings = hup.contact_table(bids_root), hup.recording_table(bids_root)
    row = hup.patient_table(bids_root, contacts, recordings).iloc[0]
    assert (row["n_included"], row["n_soz_included"], row["n_soz_dropped"]) == (1, 1, 1)
    assert row["n_recordings"] == 2


def test_load_keeps_included_contacts(bids_root):
    edf = hup.interictal_edfs(bids_root)[0]
    raw = hup.load_recording(edf, hup.contact_table(bids_root))
    assert raw.ch_names == ["A1"]


def test_unknown_label_fails():
    with pytest.raises(ValueError):
        hup.parse_labels("seizure")
