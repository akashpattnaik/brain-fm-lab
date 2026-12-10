import numpy as np
import pandas as pd
from brainfm.eval.spikes.aied import FS, candidates, group_events, preprocess, spectrogram_image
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


def test_template_proposes_planted_spikes():
    found = candidates(synthetic(FS)[0]) / FS
    assert count_matches(np.array(SPIKE_TIMES), found, 0.1) == len(SPIKE_TIMES)


def test_event_grouping_counts_channels():
    hits = pd.DataFrame({"channel": [0, 1, 2, 0], "start": [1000, 1100, 1200, 9000]})
    assert group_events(hits)["n_channels"].tolist() == [3, 3, 3, 1]


def test_preprocess_resamples_to_200_hz():
    assert preprocess(synthetic(1000), 1000).shape == (2, 30 * FS)


def test_spectrogram_image_is_rgb():
    assert spectrogram_image(synthetic(FS)[0, : 2 * FS]).mode == "RGB"
