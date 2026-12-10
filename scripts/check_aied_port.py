"""Compare our AiED port with the sample output shipped in the AiED repository.

Usage: uv run python scripts/check_aied_port.py <dir with sample_eegdata.csv and
sample_finalspikes.csv from github.com/ecoglab/aied> [seconds]
"""

import ast
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from brainfm.eval.spikes.aied import FS, MAX_CHANNELS, AiedDetector, group_events


def compare(theirs: set, mine: set) -> dict:
    """Agreement between two sets of (start sample, channels) events."""
    ours = np.array([s for s, _ in mine])
    near = [bool(len(ours)) and np.abs(ours - s).min() <= FS / 2 for s, _ in theirs]
    return {
        "published": len(theirs),
        "ours": len(mine),
        "identical": len(theirs & mine),
        "published_within_half_second": float(np.mean(near)),
    }


def main(argv: list[str]) -> None:
    sample = Path(argv[0])
    x = pd.read_csv(sample / "sample_eegdata.csv", header=None).to_numpy(float)
    expected = pd.read_csv(sample / "sample_finalspikes.csv")
    seconds = int(argv[1]) if len(argv) > 1 else None
    if seconds:
        x = x[:, : seconds * FS]
        expected = expected[expected.spikeStart < x.shape[1] - 5 * FS]

    detector = AiedDetector()
    hits = group_events(detector.classify_candidates(x))
    ours = hits.groupby("event").agg(
        spikeStart=("start", "mean"), channels=("channel", set), n=("n_channels", "first")
    )
    ours = ours[ours.n < MAX_CHANNELS]
    ours["spikeStart"] = ours.spikeStart.astype(int)
    if seconds:
        ours = ours[ours.spikeStart < x.shape[1] - 5 * FS]

    theirs = {
        (r.spikeStart, frozenset(map(int, ast.literal_eval(r.channels))))
        for r in expected.itertuples()
    }
    mine = {(int(r.spikeStart), frozenset(int(c) for c in r.channels)) for r in ours.itertuples()}
    print(f"checkpoint saved in training mode: {detector.training}")
    print(compare(theirs, mine))


if __name__ == "__main__":
    main(sys.argv[1:])
