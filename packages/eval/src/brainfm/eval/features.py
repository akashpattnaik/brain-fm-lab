"""Per-contact features (ADR 0011). Signal features are cached per recording by
scripts/build_hup_features.py; here they are pooled over time and normalised within patient.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from safetensors import safe_open
from scipy import signal
from scipy.spatial.distance import pdist, squareform

from brainfm.eval.spikes.rate import spike_rate

BANDS = ((1, 4), (4, 8), (8, 13), (13, 30), (30, 55), (65, 115))
BAND_COLUMNS = [f"bp_{lo}_{hi}" for lo, hi in BANDS]
FIRST5_WINDOWS = 37
WINDOW_S = 8.0


def load_band_power(path: Path, names: list[str]) -> np.ndarray:
    """Cached (windows, contacts, bands), only if its contacts are `names` in order."""
    with safe_open(path, framework="numpy") as f:
        if json.loads(f.metadata()["contacts"]) != list(names):
            raise ValueError(f"{path.name}: cached contacts do not match the table")
        return f.get_tensor("power")


def events_in_windows(derived: Path, recording: str, windows: int) -> pd.DataFrame:
    """Detections inside the first `windows` full windows, the span band power covers."""
    found = pd.read_parquet(derived / "spikes" / "janca" / f"{recording}.parquet")
    return found[found["time_s"] < windows * WINDOW_S]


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


def window_embeddings(
    derived: Path, variant: str, recordings: pd.DataFrame, names: list[str], pooling: str
) -> np.ndarray:
    """One patient's (windows, contacts, 768) embeddings from the per-window cache."""
    runs = recordings.sort_values("recording")
    if pooling == "first5":
        runs = runs.iloc[:1]
    windows = []
    for run in runs.itertuples():
        path = derived / "embeddings" / variant / f"{run.recording}.safetensors"
        with safe_open(path, framework="numpy") as f:
            if json.loads(f.metadata()["contacts"]) != list(names):
                raise ValueError(f"{path.name}: cached contacts do not match the table")
            values = f.get_tensor("embedding")
        windows.append(values[:FIRST5_WINDOWS] if pooling == "first5" else values)
    return np.concatenate(windows)


def pooled_embedding(
    derived: Path, variant: str, recordings: pd.DataFrame, names: list[str], pooling: str
) -> np.ndarray:
    """One patient's (contacts, features) embedding from the per-window cache.

    "all" is the mean over every window, "first5" the mean over the first 37 windows of the
    first run, "meanstd" the mean and standard deviation over every window, side by side.
    """
    if pooling not in ("all", "first5", "meanstd"):
        raise ValueError(f"unknown pooling {pooling!r}")
    stacked = window_embeddings(derived, variant, recordings, names, pooling).astype(np.float32)
    if pooling == "meanstd":
        return np.hstack([stacked.mean(axis=0), stacked.std(axis=0)])
    return stacked.mean(axis=0)


def embedding_columns(frame: pd.DataFrame, variant: str) -> list[str]:
    return [c for c in frame.columns if c.startswith(f"{variant}|")]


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
        cached = load_band_power(derived / "bandpower" / f"{run.recording}.safetensors", names)
        if pooling == "first5":
            cached = cached[:FIRST5_WINDOWS]
        events.append(events_in_windows(derived, run.recording, len(cached)))
        power.append(cached)
        seconds += len(cached) * WINDOW_S
    rate = spike_rate(pd.concat(events), names, seconds)
    return rate.to_numpy(), np.concatenate(power).mean(axis=0)


def contact_features(
    derived: Path, pooling: str, subjects: list[str], variants: tuple[str, ...] = ()
) -> pd.DataFrame:
    """Included contacts of the given patients with every feature and the labels.

    `variants` adds z-scored model embeddings, in columns named "<variant>|<i>". With
    "meanstd" pooling only the embeddings change; the other features pool as in "all".
    """
    contacts = pd.read_parquet(derived / "tables" / "contacts.parquet")
    recordings = pd.read_parquet(derived / "tables" / "recordings.parquet")
    regions = pd.read_parquet(derived / "regions.parquet")
    contacts = contacts[contacts["included"] & contacts["subject"].isin(subjects)]
    merged = contacts.merge(regions, on=["subject", "contact"], validate="1:1")
    if len(merged) != len(contacts) or set(merged["subject"]) != set(subjects):
        raise ValueError("contacts or patients are missing from the tables or regions")
    contacts = merged
    frames = []
    for subject, rows in contacts.groupby("subject", sort=True):
        rows = rows.sort_values("order").copy()
        names = list(rows["contact"])
        runs = recordings[recordings["subject"] == subject]
        rate, power = pooled_signal(
            derived, runs, names, "all" if pooling == "meanstd" else pooling
        )
        rows["density"] = zscore(density(rows[["x", "y", "z"]].to_numpy(float)))
        rows["spike_rate"] = rate
        rows["spike_z"] = zscore(np.log1p(rate))
        rows[BAND_COLUMNS] = zscore(power)
        for variant in variants:
            values = zscore(pooled_embedding(derived, variant, runs, names, pooling))
            columns = [f"{variant}|{i}" for i in range(values.shape[1])]
            rows = pd.concat([rows, pd.DataFrame(values, rows.index, columns)], axis=1)
        frames.append(rows)
    return pd.concat(frames, ignore_index=True)
