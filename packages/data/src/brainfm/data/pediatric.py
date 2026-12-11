"""Pediatric ds005398 (ADR 0016): label tables, eligibility, download and loading of one subject.

The cloned repository holds the tables; each EDF is a git-annex pointer whose name carries the
file's size and checksum, which downloads are checked against.
"""

import hashlib
import re
import subprocess
import urllib.request
from pathlib import Path

import mne
import numpy as np
import pandas as pd

S3 = "https://s3.amazonaws.com/openneuro.org/ds005398"
SEGMENT_S = 304.0  # 38 windows of 8 s, about the length of a HUP recording
MAX_S = 2 * SEGMENT_S  # about 10 minutes, the HUP median per subject (ADR 0016)


def clean(name: str) -> str:
    """Contact name without the export's `POL `/`EEG ` prefix and reference suffix."""
    return re.sub(r"^(POL|EEG) |-(AV|Ref|REF)$", "", name).strip()


def read_tsv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, sep="\t", dtype=str, keep_default_na=False, encoding="utf-8-sig")


def contact_table(root: Path, subject: str) -> pd.DataFrame:
    """One row per channel. `included` are not bad and have a position, as on HUP.

    A label that is `n/a` is False with its `_known` column False. `bipolar` marks a
    recording made as contact pairs, which ADR 0016 excludes.
    """
    folder = root / subject
    channels = read_tsv(next(folder.rglob("*_channels.tsv")))
    electrodes = read_tsv(next(folder.rglob("*_electrodes.tsv")))
    xyz = electrodes.set_index("name")[["x", "y", "z"]].apply(pd.to_numeric, errors="coerce")
    xyz = xyz.dropna() / 1000  # metres
    names = channels["name"].map(clean)
    key = np.where(channels["name"].isin(xyz.index), channels["name"], names)
    positions = xyz.reindex(key).reset_index(drop=True)
    flag = {c: pd.to_numeric(channels[c], errors="coerce") for c in ("soz", "resection", "bad")}
    table = pd.DataFrame(
        {
            "subject": subject,
            "contact": channels["name"],
            "order": range(len(channels)),
            "type": channels["type"].str.lower(),
            "soz": flag["soz"] == 1,
            "soz_known": flag["soz"].notna(),
            "resected": flag["resection"] == 1,
            "resected_known": flag["resection"].notna(),
        }
    ).join(positions)
    good = (channels["status"] != "bad") & (flag["bad"] != 1)
    table["included"] = good & positions.notna().all(axis=1)
    table["bipolar"] = bool(names.str.contains("-").mean() > 0.5)
    return table


def edf_path(root: Path, subject: str) -> str:
    """The recording's path inside the repository."""
    listed = subprocess.run(
        ["git", "-C", str(root), "ls-tree", "-r", "--name-only", "HEAD", subject],
        capture_output=True, text=True, check=True,
    ).stdout.split()  # fmt: skip
    (path,) = [p for p in listed if p.endswith("_ieeg.edf")]
    return path


def annex_key(root: Path, path: str) -> tuple[int, str, str]:
    """(size, hash name, digest) from the pointer git stores in place of an annexed file."""
    target = subprocess.run(
        ["git", "-C", str(root), "cat-file", "-p", f"HEAD:{path}"],
        capture_output=True, text=True, check=True,
    ).stdout  # fmt: skip
    found = re.search(r"(MD5|SHA256)E?-s(\d+)--([0-9a-f]+)", target)
    if not found:
        raise ValueError(f"{path}: no annex key")
    return int(found[2]), found[1].lower(), found[3]


def download(url: str, out: Path, size: int, kind: str, expected: str) -> Path:
    """Fetch `url` to `out`; a file that does not match the key is removed and refused."""
    out.parent.mkdir(parents=True, exist_ok=True)
    digest, written = hashlib.new(kind), 0
    with urllib.request.urlopen(url, timeout=120) as response, out.open("wb") as f:
        while chunk := response.read(1 << 20):
            digest.update(chunk)
            written += f.write(chunk)
    if (written, digest.hexdigest()) != (size, expected):
        out.unlink()
        raise ValueError(f"{url}: download does not match the pinned snapshot")
    return out


def segments(n_times: int, sfreq: float) -> list[tuple[int, int]]:
    """Sample ranges of about SEGMENT_S over the first MAX_S; cuts fall between windows."""
    step = int(round(SEGMENT_S * sfreq))
    n_times = min(n_times, int(round(MAX_S * sfreq)))
    starts = [i * step for i in range(max(1, round(n_times / step)))]
    return list(zip(starts, [*starts[1:], n_times], strict=True))


def signal_stretches(
    data: np.ndarray, sfreq: float, window_s: float = 8.0
) -> list[tuple[int, int]]:
    """Sample ranges left after dropping blank windows: those with a second in which every
    channel is constant.

    `data` is (channels, samples). Neighbouring windows stay together, so nothing is spliced.
    A stretch shorter than one window is dropped.
    """
    size, second = int(round(window_s * sfreq)), int(round(sfreq))
    out: list[tuple[int, int]] = []
    for start in range(0, data.shape[1], size):
        chunk = data[:, start : start + size]
        pieces = (chunk[:, i : i + second] for i in range(0, chunk.shape[1] - second + 1, second))
        if any(np.ptp(x, axis=1).max() < 1e-9 for x in pieces):  # volts
            continue
        stop = start + chunk.shape[1]
        if out and out[-1][1] == start:
            out[-1] = (out[-1][0], stop)
        else:
            out.append((start, stop))
    return [(a, b) for a, b in out if b - a >= size]


def load_recording(
    edf: Path, contacts: pd.DataFrame, start: int = 0, stop: int | None = None
) -> mne.io.RawArray:
    """The included contacts, common average referenced, with an MNI montage (as for HUP).

    Only samples `start` to `stop` are read, so long recordings fit in memory.
    """
    keep = contacts[contacts["included"]]
    names = list(keep["contact"])
    raw = mne.io.read_raw_edf(edf, preload=False, verbose="error")
    if missing := set(names) - set(raw.ch_names):
        raise ValueError(f"{edf.name}: channels missing from the recording: {sorted(missing)[:5]}")
    data = raw.get_data(picks=names, start=start, stop=stop)
    data -= data.mean(axis=0)
    info = mne.create_info(names, raw.info["sfreq"], list(keep["type"]))
    out = mne.io.RawArray(data, info, verbose="error")
    montage = mne.channels.make_dig_montage(
        ch_pos=dict(zip(names, keep[["x", "y", "z"]].to_numpy(float), strict=True)),
        coord_frame="mni_tal",
    )
    out.set_montage(montage, verbose="error")
    return out
