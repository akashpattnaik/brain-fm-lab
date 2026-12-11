import numpy as np
from brainfm.eval import pooling


def tokens():
    x = np.zeros((100, 2, 3), dtype=np.float16)
    x[:6, 1] = 10.0  # contact 1 has a brief burst
    return x


def test_upper_and_rare_keep_a_brief_burst_that_the_mean_dilutes():
    x = tokens()
    assert x.mean(axis=0)[1, 0] < 1
    assert pooling.upper(x)[1, 0] == 10 and pooling.upper(x)[0, 0] == 0
    assert pooling.rare(x)[1, 0] == 10 and pooling.rare(x)[0, 0] == 0


def test_event_mask_marks_the_tokens_holding_events_and_ignores_the_tail():
    mask = pooling.event_mask(np.array([0.1, 0.4, 1.6, 99.0]), 6)
    assert mask.tolist() == [True, False, False, True, False, False]


def test_upper_scores_is_a_percentile_of_token_scores():
    x = tokens()
    found = pooling.upper_scores(x, np.eye(3)[:, :2], chunk=7)
    assert found.shape == (2, 2)
    assert found[1].tolist() == [10.0, 10.0] and found[0].tolist() == [0.0, 0.0]


def test_time_series_keeps_each_contact_and_moment_in_its_place():
    cached = np.zeros((2, 3, 16, 1))  # windows, contacts, steps
    cached[1, 2, 5] = 7
    out = pooling.time_series(cached)
    assert out.shape == (32, 3, 1) and out[16 + 5, 2, 0] == 7 and out.sum() == 7
