import numpy as np
import pytest
from brainfm.eval.spikes.janca import detect
from brainfm.eval.spikes.scoring import count_matches

SPIKE_TIMES = (5.0, 12.0, 21.0)


def synthetic(sfreq: int, seconds: int = 30) -> np.ndarray:
    """Noise with sharp biphasic transients at SPIKE_TIMES on the first of two channels."""
    x = np.random.default_rng(0).normal(0, 1, (2, seconds * sfreq))
    t = np.arange(-int(0.05 * sfreq), int(0.05 * sfreq)) / sfreq
    spike = 40 * np.exp(-((t / 0.012) ** 2)) - 15 * np.exp(-(((t - 0.025) / 0.015) ** 2))
    for time in SPIKE_TIMES:
        start = int(time * sfreq) - len(t) // 2
        x[0, start : start + len(t)] += spike
    return x


def test_finds_planted_spikes():
    events = detect(synthetic(500), 500, ["a", "b"])
    found = events.loc[events.channel == "a", "time_s"].to_numpy()
    assert count_matches(np.array(SPIKE_TIMES), found, 0.1) == len(SPIKE_TIMES)


def test_rejects_transposed_input():
    with pytest.raises(ValueError):
        detect(synthetic(500).T, 500, ["a", "b"])
