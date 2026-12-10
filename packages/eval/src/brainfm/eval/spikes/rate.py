"""Spike rate per channel, the quantity compared between methods."""

import numpy as np
import pandas as pd


def spike_rate(events: pd.DataFrame, ch_names: list[str], duration_s: float) -> pd.Series:
    """Spikes per minute for every channel, including channels with none."""
    if not np.isfinite(duration_s) or duration_s <= 0:
        raise ValueError("duration_s must be positive")
    counts = events["channel"].value_counts().reindex(ch_names, fill_value=0)
    return (counts * 60.0 / duration_s).rename("spikes_per_min")
