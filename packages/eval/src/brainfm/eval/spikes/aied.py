"""AiED detector (Quon et al.), ported from https://github.com/ecoglab/aied at commit cfa17cc.

MIT License, Copyright (c) 2021 Dartmouth Epilepsy and Cognition Lab (see AIED_LICENSE).
Template matching proposes candidates; a ResNet-18 classifies a 2 s spectrogram image of each.
Constants and rendering follow the original notebook so that its published sample output can be
reproduced (scripts/check_aied_port.py).
"""

import io
from pathlib import Path

import matplotlib
import mne
import numpy as np
import pandas as pd
import torch
from matplotlib.figure import Figure
from PIL import Image
from scipy import signal
from torchvision import models, transforms

from . import aied_weights

FS = 200  # the network was trained on 200 Hz spectrograms
THRESHOLD = 7
EVENT_WINDOW_S = 3
MAX_CHANNELS = 12  # events seen on this many channels or more are rejected

_kernel = np.array([-2, -1, 1, 2]) / 8
TEMPLATE = np.convolve(_kernel, np.convolve(signal.windows.triang(12), _kernel, "valid"), "full")
_to_input = transforms.Compose(
    [
        transforms.Resize(224),
        transforms.Pad(1, fill=0),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ]
)


def preprocess(x: np.ndarray, sfreq: float, line_freq: float = 60.0) -> np.ndarray:
    """Notch (mains and harmonics), 1-250 Hz band-pass, resample to 200 Hz."""
    x = np.asarray(x, dtype=float)
    freqs = np.arange(line_freq, int(sfreq / 2) - 1, line_freq)
    if len(freqs):
        x = mne.filter.notch_filter(x, sfreq, freqs, verbose="error")
    if sfreq > 500:
        x = mne.filter.filter_data(x, sfreq, None, 250.0, verbose="error")
    x = mne.filter.filter_data(x, sfreq, 1.0, None, verbose="error")
    if sfreq != FS:
        x = mne.filter.resample(x, up=FS, down=sfreq, npad="auto", verbose="error")
    return x


def candidates(channel: np.ndarray) -> np.ndarray:
    """Template-matched peak samples of one preprocessed channel."""
    n, width = len(channel), len(TEMPLATE)
    channel = signal.detrend(channel, type="constant")
    corr = np.convolve(channel, TEMPLATE, "valid")
    window = np.full(FS, 1 / FS)
    std = np.sqrt(
        np.median(np.convolve(corr**2, window, "valid") - np.convolve(corr, window, "valid") ** 2)
    )
    if not std > 0:
        return np.array([], dtype=int)
    z = (corr - corr.mean()) / std
    z[1] = z[-1] = 0
    z = np.abs(z)
    # rising-edge peaks above threshold, at least one template apart, larger first
    dz = np.diff(z)
    peaks = np.flatnonzero((np.r_[dz, 0] <= 0) & (np.r_[0, dz] > 0))
    peaks = peaks[(peaks > 0) & (peaks < len(z) - 1) & (z[peaks] >= THRESHOLD)]
    order = peaks[np.argsort(z[peaks])][::-1]
    removed = np.zeros(len(order), dtype=bool)
    for i, p in enumerate(order):
        if not removed[i]:
            removed |= (order >= p - width) & (order <= p + width)
            removed[i] = False
    peaks = np.sort(order[~removed]) + int(np.ceil(width / 2))
    return peaks[(peaks > width) & (peaks <= n - width)]


def spectrogram_image(clip: np.ndarray) -> Image.Image:
    with matplotlib.rc_context(matplotlib.rcParamsDefault):
        fig = Figure(figsize=(3, 3))
        ax = fig.add_subplot()
        ax.specgram(clip, NFFT=51, Fs=FS, noverlap=25, detrend="linear", cmap="YlOrRd")
        ax.axis("off")
        ax.set_xlim(0, 2)
        ax.set_ylim(0, 100)
        buffer = io.BytesIO()
        fig.savefig(buffer, format="png", dpi=300)
    return Image.open(buffer).convert("RGB")


class AiedDetector:
    """Loads the pinned checkpoint once; call :meth:`detect` per recording."""

    def __init__(self, weights_dir: str | Path = "data/models/aied", device: str = "cpu"):
        state, training = aied_weights.read_legacy(aied_weights.fetch(Path(weights_dir)))
        model = models.resnet18(num_classes=state["fc.weight"].shape[0])
        model.load_state_dict(state)
        # Keep the mode the checkpoint was saved in: the original never calls eval().
        self.model = model.train(training).to(device)
        self.training, self.device = training, device

    @torch.no_grad()
    def classify(self, clips: list[np.ndarray]) -> np.ndarray:
        """True where a 2 s clip is classed as a discharge (network class 0)."""
        out = []
        # In training mode batch norm depends on the batch, and the original used batches of 1.
        step = 1 if self.training else 32
        for i in range(0, len(clips), step):
            batch = torch.stack([_to_input(spectrogram_image(c)) for c in clips[i : i + step]])
            out += (self.model(batch.to(self.device)).argmax(1) == 0).tolist()
        return np.array(out, dtype=bool)

    def classify_candidates(self, x: np.ndarray) -> pd.DataFrame:
        """Accepted candidates (channel index, window start) of a preprocessed 200 Hz array."""
        meta, clips = [], []
        for index, channel in enumerate(x):
            starts = candidates(channel) - len(TEMPLATE)
            if not len(starts):
                continue
            b, a = signal.iirnotch(60.0, 30.0, FS)  # second notch, as in the original
            filtered = signal.filtfilt(b, a, channel)
            n = len(filtered)
            for start in starts:
                if start - FS < 0:  # the original fails here and drops the candidate
                    continue
                if start + FS > n - 1:  # pad the tail with the channel mean
                    tail = np.full(start + FS - (n - 1), filtered.mean())
                    clip = np.r_[filtered[start - FS : n - 1], tail]
                else:
                    clip = filtered[start - FS : start + FS]
                meta.append((index, int(start)))
                clips.append(clip)
        keep = self.classify(clips)
        frame = pd.DataFrame(meta, columns=["channel", "start"])
        return frame[keep].sort_values("start", kind="stable").reset_index(drop=True)

    def detect(
        self, x: np.ndarray, sfreq: float, ch_names: list[str], line_freq: float = 60.0
    ) -> pd.DataFrame:
        if np.shape(x)[0] != len(ch_names):
            raise ValueError("x must be (channels, samples) matching ch_names")
        hits = group_events(self.classify_candidates(preprocess(x, sfreq, line_freq)))
        hits = hits[hits["n_channels"] < MAX_CHANNELS]
        return pd.DataFrame(
            {
                "channel": [ch_names[i] for i in hits["channel"]],
                "time_s": (hits["start"] + len(TEMPLATE)) / FS,
            }
        ).reset_index(drop=True)


def group_events(hits: pd.DataFrame) -> pd.DataFrame:
    """Add the 3 s event each hit belongs to and how many channels that event spans."""
    hits = hits.copy()
    if hits.empty:
        return hits.assign(event=pd.Series(dtype=int), n_channels=pd.Series(dtype=int))
    edges = np.arange(hits["start"].min(), hits["start"].max(), FS * EVENT_WINDOW_S)
    hits["event"] = np.digitize(hits["start"], edges)
    hits["n_channels"] = hits.groupby("event")["channel"].transform("nunique")
    return hits
