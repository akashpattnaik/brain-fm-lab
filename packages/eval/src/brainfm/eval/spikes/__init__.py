"""Interictal spike detectors behind one interface (docs/decisions/0009-spike-detector.md).

``detect(x, sfreq, ch_names, line_freq) -> DataFrame[channel, time_s]``, with ``x`` shaped
(channels, samples). Re-referencing and bad-channel removal are the caller's job, so that every
method in the comparison sees the same signal (ADR 0008).
"""

import numpy as np
import pandas as pd

from .aied import AiedDetector
from .janca import detect as detect_janca

__all__ = ["AiedDetector", "detect_janca", "spike_rate"]


def spike_rate(events: pd.DataFrame, ch_names: list[str], duration_s: float) -> pd.Series:
    """Spikes per minute for every channel, including channels with none."""
    if not np.isfinite(duration_s) or duration_s <= 0:
        raise ValueError("duration_s must be positive")
    counts = events["channel"].value_counts().reindex(ch_names, fill_value=0)
    return (counts * 60.0 / duration_s).rename("spikes_per_min")
