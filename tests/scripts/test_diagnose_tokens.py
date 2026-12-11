import numpy as np
import pandas as pd


def test_spiking_marks_each_contact_in_its_own_token(load_script):
    module = load_script("diagnose_tokens")
    events = pd.DataFrame({"channel": ["b", "b", "a"], "time_s": [0.2, 1.2, 0.7]})
    out = module.spiking(events, ["a", "b"], 4)
    assert out.tolist() == [[False, True], [True, False], [False, True], [False, False]]


def test_sample_is_balanced_and_standardised(load_script):
    module = load_script("diagnose_tokens")
    rng = np.random.default_rng(0)
    tokens = rng.normal(5, 2, (200, 3, 4)).astype(np.float16)
    labels = np.zeros((200, 3), dtype=bool)
    labels[:20, 0] = True
    x, y = module.sample(tokens, labels, rng, per_class=15)
    assert x.shape == (30, 4) and y.sum() == 15
    assert abs(x.mean()) < 0.5


def test_within_contact_ignores_how_loud_a_contact_is_overall(load_script):
    module = load_script("diagnose_tokens")
    labels = np.zeros((40, 2), dtype=bool)
    labels[:12] = True
    scores = np.stack([labels[:, 0] * 1.0, labels[:, 1] * 1.0 + 100], axis=1)
    assert module.within_contact(scores, labels) == [1.0, 1.0]
    assert module.within_contact(scores, np.zeros_like(labels)) == []
