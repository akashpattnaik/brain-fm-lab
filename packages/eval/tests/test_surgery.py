import numpy as np
import pandas as pd
import pytest
from brainfm.eval import surgery


def make(n=12):
    """Seizure-free subjects (even) had their onset contacts removed; the rest did not."""
    contacts, patients = [], []
    for p in range(n):
        free = p % 2 == 0
        soz = np.arange(10) < 3
        resected = np.arange(10) < 4 if free else np.arange(10) >= 6
        contacts.append(
            pd.DataFrame({"subject": f"s{p}", "soz": soz, "resected": resected}).assign(
                model=np.where(soz, 0.9, 0.1)
            )
        )
        patients.append({"subject": f"s{p}", "outcome": "S" if free else "F"})
    return pd.concat(contacts, ignore_index=True), pd.DataFrame(patients)


def test_channel_test_keeps_onset_and_preserved_contacts_of_seizure_free_subjects():
    contacts, patients = make()
    kept = surgery.channel_contacts(contacts, surgery.seizure_free(patients))
    assert set(kept["subject"]) == {f"s{p}" for p in range(0, 12, 2)}
    assert len(kept) == 6 * 9  # the one resected contact outside the onset zone is dropped
    table = surgery.channel_test(contacts, surgery.seizure_free(patients), ["model"])
    assert table.set_index("metric").loc["auroc", "mean"] == 1


def test_ratios_are_shares_of_score_and_of_top_contacts():
    contacts, _ = make(2)
    ratio = surgery.resection_ratio(contacts, "model")
    assert ratio["s0"] == pytest.approx((3 * 0.9 + 0.1) / (3 * 0.9 + 7 * 0.1))
    assert ratio["s1"] == pytest.approx(0.4 / 3.4)
    assert surgery.top_share(contacts, "model").to_dict() == {"s0": 1.0, "s1": 0.0}


def test_outcome_auc_compares_with_how_much_was_removed():
    contacts, patients = make()
    ratios = surgery.outcome_ratios(contacts, ["model"])
    table = surgery.outcome_auc(ratios, surgery.seizure_free(patients), n=200)
    table = table.set_index("method")["mean"]
    assert table["model"] == 1 and table["clinician_soz"] == 1
    assert table["resected_fraction"] == 0.5
    assert table["model - resected_fraction"] == 0.5


def test_per_subject_channel_values_cover_seizure_free_subjects_only():
    contacts, patients = make()
    table = surgery.channel_per_subject(contacts, surgery.seizure_free(patients), ["model"])
    assert list(table["subject"]) == sorted(f"s{p}" for p in range(0, 12, 2))
    assert (table["auroc"] == 1).all()
    assert table["positive_share"].tolist() == pytest.approx([3 / 9] * 6)
