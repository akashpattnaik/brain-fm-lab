import pandas as pd
import pytest
from brainfm.eval.spikes.rate import spike_rate

EVENTS = pd.DataFrame({"channel": ["a", "a"], "time_s": [1.0, 2.0]})


def test_silent_channels_count_as_zero():
    assert spike_rate(EVENTS, ["a", "b"], 60).tolist() == [2.0, 0.0]


def test_duration_must_be_positive():
    with pytest.raises(ValueError):
        spike_rate(EVENTS, ["a"], 0)
