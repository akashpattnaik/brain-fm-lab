"""Score Janca and AiED on the Falach annotated discharges (ADR 0009).

Downloads the BIDS archive (CC BY-NC) into data/falach/ if absent. Both detectors get the same
common-average-referenced signal and their published defaults.

Usage: uv run python scripts/score_spike_detectors.py
"""

import hashlib
import urllib.request
import zipfile
from pathlib import Path

import mne
import pandas as pd
from brainfm.eval.spikes import AiedDetector, detect_janca
from brainfm.eval.spikes.scoring import score

URL = "https://ndownloader.figshare.com/files/51412736"  # figshare 26131978, version 3
MD5 = "cdf392d5f92ba106b1f6794844147109"
ROOT = Path("data/falach")
BIDS = ROOT / "bids" / "ieeg_ieds_bids"


def fetch() -> None:
    archive = ROOT / "falach.zip"
    if not archive.exists():
        ROOT.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(URL, archive)
    if hashlib.md5(archive.read_bytes()).hexdigest() != MD5:
        raise ValueError(f"{archive} does not match the pinned version")
    if not BIDS.exists():
        with zipfile.ZipFile(archive) as z:
            z.extractall(BIDS.parent)


def load(subject: str):
    """Signal (common average of the non-bipolar channels), rate, names and annotations."""
    stem = BIDS / subject / "ieeg" / f"{subject}_task-sleep"
    raw = mne.io.read_raw_edf(f"{stem}_ieeg.edf", preload=True, verbose="error")
    x, names = raw.get_data(), raw.ch_names
    monopolar = [i for i, name in enumerate(names) if "-" not in name]
    x[monopolar] -= x[monopolar].mean(axis=0)
    marks = pd.read_csv(
        BIDS / "derivatives" / f"{subject}_task-sleep_events_interpretation.tsv", sep="\t"
    )
    truth = (
        marks.assign(channel=marks["chans"].str.split())
        .explode("channel")
        .rename(columns={"time_in_sec": "time_s"})[["channel", "time_s"]]
        .dropna()
    )
    return x, raw.info["sfreq"], names, truth


def main() -> None:
    fetch()
    aied = AiedDetector()
    rows = []
    for subject in sorted(p.name for p in BIDS.glob("sub-*")):
        x, sfreq, names, truth = load(subject)
        # Tel Aviv (sub-01..09) has 50 Hz mains, UCLA (sub-10..25) 60 Hz.
        line_freq = 50.0 if int(subject[4:]) <= 9 else 60.0
        unknown = sorted(set(truth["channel"]) - set(names))
        truth = truth[truth["channel"].isin(names)]
        for name, detect in (("janca", detect_janca), ("aied", aied.detect)):
            result = score(truth, detect(x, sfreq, names, line_freq=line_freq))
            rows.append(
                {"subject": subject, "detector": name, **result, "unmatched_names": len(unknown)}
            )
        print(
            subject,
            {r["detector"]: round(r["f1"], 3) for r in rows[-2:]},
            unknown[:5] or "",
            flush=True,
        )
    table = pd.DataFrame(rows)
    table.to_csv("docs/benchmarks/spike-detectors-falach.csv", index=False, float_format="%.4f")
    summary = table.groupby("detector")[["precision", "sensitivity", "f1"]]
    print(summary.median().round(3).to_string())
    print(summary.quantile(0.25).round(3).to_string())
    print(summary.quantile(0.75).round(3).to_string())
    print(table.groupby("detector")[["n_truth", "n_found"]].sum().to_string())


if __name__ == "__main__":
    main()
