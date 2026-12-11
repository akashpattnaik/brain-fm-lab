import sys

import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def module(load_script, pytestconfig):
    sys.path.insert(0, str(pytestconfig.rootpath / "scripts"))  # it imports child_trained
    return load_script("learning_curve")


def cohort(n_subjects, seed):
    rng = np.random.default_rng(seed)
    rows = []
    for s in range(n_subjects):
        for i in range(12):
            soz = i < 4
            rows.append((f"sub-{seed}x{s:02d}", soz, rng.normal(2 * soz, 0.3), rng.normal()))
    return pd.DataFrame(rows, columns=["subject", "soz", "pretrained|0", "pretrained|1"])


def test_draw_is_without_replacement_and_repeatable(module):
    pool = list("abcdefgh")
    found = module.draw(pool, 4, seed=1)
    assert len(set(found)) == 4 and found == module.draw(pool, 4, seed=1)
    assert module.draw(pool, module.ALL, seed=1) == pool


def test_tasks_never_train_on_a_scored_subject(module):
    frames = {"children": cohort(20, 1), "adults": cohort(15, 2)}
    folds = {k: [{s: i % 5 for i, s in enumerate(sorted(f["subject"].unique()))}]
             for k, f in frames.items()}  # fmt: skip
    found = list(module.tasks(frames, folds, repeat=0))
    assert all(not set(held) & set(train) for *_, held, train in found)
    assert any(method == module.NULL for _, _, method, _, _ in found)


def test_fit_and_score_learns_from_the_training_subjects_only(module):
    train, test = cohort(8, 1), cohort(3, 2)
    blocks = [("linear", ["pretrained|0", "pretrained|1"])]
    scores = module.fit_and_score(train, test, blocks, [0.1, 1.0], seed=0)
    assert len(scores) == len(test)
    assert scores[test["soz"]].mean() > scores[~test["soz"]].mean()


def test_per_subject_on_children_drops_removed_non_onset_contacts(module):
    frame = pd.DataFrame(
        {
            "subject": "a",
            "soz": [True, False, False],
            "resected": [True, True, False],
            "resected_known": True,
            "inside": True,
        }
    )
    scores = pd.Series([2.0, 3.0, 1.0])  # the removed contact would outrank the onset one
    assert module.per_subject(frame, scores, channel=True)["a"] == 1.0
    assert module.per_subject(frame, scores, channel=False)["a"] == 0.5


def test_summarise_reports_the_gap_to_spike_rate(module):
    rows = []
    for subject in "abcd":
        for source, target, size, method, value in [
            ("children", "children", 56, "model", 0.9),
            ("children", "children", module.ALL, "model", 0.9),
            ("children", "children", module.ALL, module.NULL, 0.6),
            ("children", "children", module.ALL, "spikes", 0.8),
            ("adults", "children", module.ALL, "model", 0.7),
        ]:
            rows.append((source, target, size, method, subject, value))
    columns = ["trained", "scored", "size", "method", "subject", "auroc"]
    out = module.summarise(pd.DataFrame(rows, columns=columns), 100)
    out = out.set_index(["trained", "size", "method"])["mean"]
    assert np.isclose(out[("children", 56, "model - spikes")], 0.1)
    assert np.isclose(out[("children", 56, "children - adults at 56")], 0.2)


def test_mark_adults_scores_only_seizure_free_subjects(module):
    frame = pd.DataFrame({"subject": ["a", "b"]})
    patients = pd.DataFrame({"subject": ["a", "b"], "outcome": ["S", "F"]})
    assert list(module.mark_adults(frame, patients)["inside"]) == [True, False]
