import numpy as np
import pandas as pd
import pytest
from brainfm.data.regions import REGIONS
from brainfm.eval import frozen
from brainfm.eval.probe import design
from sklearn.linear_model import LogisticRegression

BLOCKS = [("region", ["region"]), ("linear", ["a", "b"])]


def make(n=12, seed=0):
    rng = np.random.default_rng(seed)
    frame = pd.DataFrame({"subject": np.repeat([f"s{i}" for i in range(n)], 10)})
    frame["soz"] = np.tile(np.arange(10) < 3, n)
    frame["region"] = rng.choice(REGIONS, len(frame))
    frame["a"] = frame["soz"] * 2 + rng.normal(size=len(frame))
    frame["b"] = 5 + 3 * rng.normal(size=len(frame))
    return frame


def test_frozen_scores_match_scikit_learn_on_new_data():
    train, new = make(), make(seed=1)
    x, x_new = design(train, new, BLOCKS, 1.0, 0)
    expected = (
        LogisticRegression(C=0.5, max_iter=5000).fit(x, train["soz"]).decision_function(x_new)
    )
    found = frozen.score(frozen.fit(train, BLOCKS, "soz", 0.5), new)
    assert found == pytest.approx(expected)


def test_penalty_is_chosen_by_cross_validated_auroc():
    frame = make()
    folds = {s: [i % 3, (i + 1) % 3] for i, s in enumerate(frame["subject"].unique())}
    c, auroc = frozen.choose_penalty(frame, BLOCKS, "soz", folds, [1e-6, 1.0])
    assert c in (1e-6, 1.0) and 0.8 < auroc <= 1


def test_a_changed_file_is_refused(tmp_path):
    checksum = frozen.save(frozen.fit(make(), BLOCKS, "soz", 1.0), tmp_path / "m.json")
    assert frozen.load(tmp_path / "m.json", checksum)["c"] == 1.0
    (tmp_path / "m.json").write_text("{}")
    with pytest.raises(ValueError, match="not the registered"):
        frozen.load(tmp_path / "m.json", checksum)


def test_unsupported_blocks_are_refused_and_signal_means_spikes_and_power():
    with pytest.raises(ValueError, match="cannot freeze"):
        frozen.fit(make(), [("rbf", ["a"])], "soz", 1.0)
    assert [kind for kind, _ in frozen.blocks_of("signal", make())] == ["linear", "linear"]
