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

sample = Path(sys.argv[1])
x = pd.read_csv(sample / "sample_eegdata.csv", header=None).to_numpy(float)
expected = pd.read_csv(sample / "sample_finalspikes.csv")
if len(sys.argv) > 2:
    x = x[:, : int(sys.argv[2]) * FS]
    expected = expected[expected.spikeStart < x.shape[1] - 5 * FS]

detector = AiedDetector()
hits = group_events(detector.classify_candidates(x))
ours = hits.groupby("event").agg(
    spikeStart=("start", "mean"), channels=("channel", set), n=("n_channels", "first")
)
ours = ours[ours.n < MAX_CHANNELS]
ours["spikeStart"] = ours.spikeStart.astype(int)
ours = ours[ours.spikeStart < x.shape[1] - 5 * FS] if len(sys.argv) > 2 else ours

theirs = {
    (r.spikeStart, frozenset(map(int, ast.literal_eval(r.channels)))) for r in expected.itertuples()
}
mine = {(int(r.spikeStart), frozenset(int(c) for c in r.channels)) for r in ours.itertuples()}
starts_t, starts_o = np.array([s for s, _ in theirs]), np.array([s for s, _ in mine])
print(f"checkpoint saved in training mode: {detector.training}")
print(f"events: published {len(theirs)}, ours {len(mine)}, identical {len(theirs & mine)}")
print(
    f"published events within 0.5 s of ours: "
    f"{np.mean([np.abs(starts_o - s).min() <= FS / 2 for s in starts_t]):.3f}"
)
