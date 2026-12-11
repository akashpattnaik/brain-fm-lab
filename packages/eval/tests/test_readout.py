import numpy as np
import torch
from brainfm.eval import readout


def make_bags(n_patients=6, windows=10, contacts=12):
    """The label shows in one window only, in the first feature."""
    rng = np.random.default_rng(0)
    bags = {}
    for p in range(n_patients):
        y = (np.arange(contacts) < 3).astype("float32")
        x = rng.normal(size=(windows, contacts, 4)).astype("float32")
        x[p % windows, :, 0] += 8 * y
        bags[f"s{p}"] = (torch.from_numpy(x), torch.from_numpy(y))
    return bags


def test_scores_do_not_depend_on_window_or_contact_order():
    torch.manual_seed(0)
    model = readout.Readout(4, 8)
    x = torch.randn(7, 5, 4)
    order = torch.tensor([3, 0, 4, 1, 2])
    with torch.no_grad():
        scores = model(x)
        assert torch.allclose(model(x[torch.randperm(7)]), scores, atol=1e-6)
        assert torch.allclose(model(x[:, order]), scores[order], atol=1e-6)


def test_cross_validate_finds_a_signal_present_in_one_window():
    bags = make_bags()
    fold = {s: i % 3 for i, s in enumerate(bags)}
    cfg = readout.ReadoutConfig(hidden=[8], decays=[0.01, 0.1], epochs=60, lr=0.02)
    scores = readout.cross_validate(bags, fold, cfg, seed=0)
    assert set(scores) == set(bags)
    labels = np.arange(12) < 3
    assert np.mean([s[labels].mean() - s[~labels].mean() for s in scores.values()]) > 1


def test_a_held_out_patient_does_not_change_its_own_model():
    bags = make_bags()
    fold = {s: i % 3 for i, s in enumerate(bags)}
    cfg = readout.ReadoutConfig(hidden=[4], decays=[0.1], epochs=2)
    before = readout.cross_validate(bags, fold, cfg, seed=0)["s0"]
    x, y = bags["s0"]
    after = readout.cross_validate({**bags, "s0": (x, 1 - y)}, fold, cfg, seed=0)["s0"]
    assert np.array_equal(before, after)
