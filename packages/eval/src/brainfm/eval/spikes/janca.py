"""Janca et al. 2015 envelope detector, imported from brainmaze-eeg (BSD-3-Clause)."""

import numpy as np
import pandas as pd
from brainmaze_eeg.spikes import detect_spikes_janca


def detect(
    x: np.ndarray,
    sfreq: float,
    ch_names: list[str],
    line_freq: float = 60.0,
    threshold: float = 3.65,
) -> pd.DataFrame:
    """Published defaults (10-60 Hz, threshold 3.65) unless a threshold is given."""
    x = np.asarray(x, dtype=float)
    if x.ndim != 2 or x.shape[0] != len(ch_names):
        raise ValueError("x must be (channels, samples) matching ch_names")
    # Per channel: brainmaze refuses 2-D input with more channels than samples.
    rows = [
        (name, i / sfreq)
        for name, signal in zip(ch_names, x, strict=True)
        for i in detect_spikes_janca(signal, sfreq, powerline=line_freq, threshold=threshold)
    ]
    return pd.DataFrame(rows, columns=["channel", "time_s"])
