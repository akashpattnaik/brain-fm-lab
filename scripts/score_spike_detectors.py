"""Score Janca and AiED on the Falach annotated discharges (ADR 0009).

Downloads the BIDS archive (CC BY-NC) into data/falach/ if absent. Both detectors get the same
common-average-referenced signal. Janca is swept over THRESHOLDS; AiED uses its published settings.
Selection follows the amendment in ADR 0009.

Usage: uv run python scripts/score_spike_detectors.py
"""

import hashlib
import urllib.request
import zipfile
from pathlib import Path

import mne
import pandas as pd
from brainfm.eval.spikes import AiedDetector, detect_janca
from brainfm.eval.spikes.scoring import rank_correlation, score
from scipy.stats import wilcoxon

URL = "https://ndownloader.figshare.com/files/51412736"  # figshare 26131978, version 3
MD5 = "cdf392d5f92ba106b1f6794844147109"
ROOT = Path("data/falach")
BIDS = ROOT / "bids" / "ieeg_ieds_bids"
DEFAULT = 3.65
THRESHOLDS = (DEFAULT, 4, 4.5, 5, 6, 7, 8, 10, 12)
SELECT = "rho_all"
OUT = Path("docs/benchmarks/spike-detectors-falach.csv")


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


def leave_one_out(janca: pd.DataFrame) -> pd.DataFrame:
    """For each patient, the row at the threshold that does best on all the other patients."""
    wide = janca.pivot(index="subject", columns="threshold", values=SELECT)
    chosen = {s: wide.drop(index=s).median().idxmax() for s in wide.index}
    rows = janca.set_index(["subject", "threshold"], drop=False)
    return rows.loc[list(chosen.items())].reset_index(drop=True).assign(detector="janca_loo")


def main() -> None:
    fetch()
    aied = AiedDetector()
    rows = []
    for subject in sorted(p.name for p in BIDS.glob("sub-*")):
        x, sfreq, names, truth = load(subject)
        # Tel Aviv (sub-01..09) has 50 Hz mains, UCLA (sub-10..25) 60 Hz.
        line_freq = 50.0 if int(subject[4:]) <= 9 else 60.0
        truth = truth[truth["channel"].isin(names)]
        marked = sorted(set(truth["channel"]))
        runs = [
            ("janca", t, detect_janca(x, sfreq, names, line_freq=line_freq, threshold=t))
            for t in THRESHOLDS
        ]
        runs.append(("aied", float("nan"), aied.detect(x, sfreq, names, line_freq=line_freq)))
        for name, threshold, found in runs:
            rows.append(
                {
                    "subject": subject,
                    "detector": name,
                    "threshold": threshold,
                    **score(truth, found),
                    "rho_all": rank_correlation(truth, found, names),
                    "rho_annotated": rank_correlation(truth, found, marked),
                }
            )
        print(subject, flush=True)
    table = pd.DataFrame(rows)
    table.to_csv(OUT, index=False, float_format="%.4f")

    janca = table[table.detector == "janca"]
    compared = pd.concat([table[table.detector == "aied"], leave_one_out(janca)])
    columns = ["rho_all", "rho_annotated", "f1", "precision", "sensitivity"]
    print("Janca by threshold (median over patients)")
    print(janca.groupby("threshold")[columns].median().round(3).to_string())
    frozen = janca.groupby("threshold")[SELECT].median().idxmax()
    print(f"frozen threshold: {frozen}")
    for quantile in (0.5, 0.25, 0.75):
        print(f"quantile {quantile}")
        print(compared.groupby("detector")[columns].quantile(quantile).round(3).to_string())
    print("patients with a defined value")
    print(compared.groupby("detector")[columns].count().to_string())
    print("leave-one-out thresholds", leave_one_out(janca).threshold.value_counts().to_dict())
    wide = compared.pivot(index="subject", columns="detector", values=SELECT).dropna()
    diff = wide.janca_loo - wide.aied
    print(
        f"{SELECT}: janca higher in {(diff > 0).sum()}, aied in {(diff < 0).sum()}, "
        f"wilcoxon p={wilcoxon(diff).pvalue:.4f}"
    )


if __name__ == "__main__":
    main()
