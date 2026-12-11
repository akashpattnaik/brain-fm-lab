"""Per-contact features (ADR 0011). Signal features are cached per recording by
scripts/build_hup_features.py; here they are pooled over time and normalised within patient.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from safetensors.numpy import load_file
from scipy import signal
from scipy.spatial.distance import pdist, squareform

from brainfm.eval.spikes.rate import spike_rate

BANDS = ((1, 4), (4, 8), (8, 13), (13, 30), (30, 55), (65, 115))
BAND_COLUMNS = [f"bp_{lo}_{hi}" for lo, hi in BANDS]
FIRST5_WINDOWS = 37


def density(xyz: np.ndarray) -> np.ndarray:
    """Quartic-kernel electrode density with radius = largest inter-contact distance."""
    d = squareform(pdist(xyz))
    radius = d.max()
    if radius == 0:
        raise ValueError("contacts share one position")
    kernel = (3 / np.pi) * (1 - (d / radius) ** 2) ** 2 / radius**2
    np.fill_diagonal(kernel, 0)
    return kernel.sum(axis=1)


def zscore(values: np.ndarray) -> np.ndarray:
    """Column-wise, over one patient's contacts; a constant column becomes zero."""
    values = np.asarray(values, dtype=float)
    spread = values.std(axis=0)
    return (values - values.mean(axis=0)) / np.where(spread > 0, spread, 1)


def band_power(x: np.ndarray, sfreq: float, window_s: float = 8.0) -> np.ndarray:
    """log10 mean power per window, contact and band: (windows, contacts, bands)."""
    n = int(round(window_s * sfreq))
    windows = x.shape[1] // n
    clips = x[:, : windows * n].reshape(x.shape[0], windows, n).transpose(1, 0, 2)
    f, psd = signal.welch(clips, sfreq, nperseg=int(2 * sfreq), axis=-1)
    bands = [psd[..., (f >= lo) & (f < hi)].mean(axis=-1) for lo, hi in BANDS]
    return np.log10(np.stack(bands, axis=-1) + 1e-30)


def pooled_signal(derived: Path, recordings: pd.DataFrame, names: list[str], pooling: str):
    """One patient's spike rate (per minute) and mean band power per contact.

    `pooling` is "all" (every recording) or "first5" (first 37 windows of the first run).
    """
    runs = recordings.sort_values("recording")
    if pooling == "first5":
        runs = runs.iloc[:1]
    elif pooling != "all":
        raise ValueError(f"unknown pooling {pooling!r}")
    events, power, seconds = [], [], 0.0
    for run in runs.itertuples():
        found = pd.read_parquet(derived / "spikes" / "janca" / f"{run.recording}.parquet")
        cached = load_file(derived / "bandpower" / f"{run.recording}.safetensors")["power"]
        duration = run.duration_s
        if pooling == "first5":
            cached, duration = cached[:FIRST5_WINDOWS], FIRST5_WINDOWS * 8.0
            found = found[found["time_s"] < duration]
        if cached.shape[1] != len(names):
            raise ValueError(f"{run.recording}: cached contacts do not match the table")
        events.append(found)
        power.append(cached)
        seconds += duration
    rate = spike_rate(pd.concat(events), names, seconds)
    return rate.to_numpy(), np.concatenate(power).mean(axis=0)


def contact_features(derived: Path, pooling: str, subjects: list[str]) -> pd.DataFrame:
    """Included contacts of the given patients with every baseline feature and the labels."""
    contacts = pd.read_parquet(derived / "tables" / "contacts.parquet")
    recordings = pd.read_parquet(derived / "tables" / "recordings.parquet")
    regions = pd.read_parquet(derived / "regions.parquet")
    contacts = contacts[contacts["included"] & contacts["subject"].isin(subjects)]
    contacts = contacts.merge(regions, on=["subject", "contact"], validate="1:1")
    frames = []
    for subject, rows in contacts.groupby("subject", sort=True):
        rows = rows.sort_values("order").copy()
        names = list(rows["contact"])
        rate, power = pooled_signal(
            derived, recordings[recordings["subject"] == subject], names, pooling
        )
        rows["density"] = zscore(density(rows[["x", "y", "z"]].to_numpy(float)))
        rows["spike_rate"] = rate
        rows["spike_z"] = zscore(np.log1p(rate))
        rows[BAND_COLUMNS] = zscore(power)
        frames.append(rows)
    return pd.concat(frames, ignore_index=True)
