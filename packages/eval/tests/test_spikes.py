import pickle

import numpy as np
import pandas as pd
import pytest
import torch
from brainfm.eval.spikes import detect_janca, spike_rate
from brainfm.eval.spikes.aied import FS, candidates, group_events
from brainfm.eval.spikes.aied_weights import read_legacy
from brainfm.eval.spikes.scoring import count_matches, rank_correlation, score
from torchvision.models.resnet import BasicBlock, ResNet

SPIKE_TIMES = (5.0, 12.0, 21.0)


def synthetic(sfreq: int, seconds: int = 30) -> np.ndarray:
    """Noise with sharp biphasic transients at SPIKE_TIMES on the first of two channels."""
    x = np.random.default_rng(0).normal(0, 1, (2, seconds * sfreq))
    t = np.arange(-int(0.05 * sfreq), int(0.05 * sfreq)) / sfreq
    spike = 40 * np.exp(-((t / 0.012) ** 2)) - 15 * np.exp(-(((t - 0.025) / 0.015) ** 2))
    for time in SPIKE_TIMES:
        start = int(time * sfreq) - len(t) // 2
        x[0, start : start + len(t)] += spike
    return x


def test_janca_finds_planted_spikes():
    events = detect_janca(synthetic(500), 500, ["a", "b"])
    found = events.loc[events.channel == "a", "time_s"].to_numpy()
    assert count_matches(np.array(SPIKE_TIMES), found, 0.1) == len(SPIKE_TIMES)


def test_janca_rejects_transposed_input():
    with pytest.raises(ValueError):
        detect_janca(synthetic(500).T, 500, ["a", "b"])


def test_aied_template_proposes_planted_spikes():
    found = candidates(synthetic(FS)[0]) / FS
    assert count_matches(np.array(SPIKE_TIMES), found, 0.1) == len(SPIKE_TIMES)


def test_aied_event_grouping_counts_channels():
    hits = pd.DataFrame({"channel": [0, 1, 2, 0], "start": [1000, 1100, 1200, 9000]})
    assert group_events(hits)["n_channels"].tolist() == [3, 3, 3, 1]


def test_checkpoint_reader_matches_torch(tmp_path):
    model = ResNet(BasicBlock, [1, 1, 1, 1], num_classes=2).eval()
    path = tmp_path / "model.pt"
    torch.save(model, path, _use_new_zipfile_serialization=False)
    state, training = read_legacy(path)
    assert not training
    assert state.keys() == model.state_dict().keys()
    assert all(torch.equal(state[k], v) for k, v in model.state_dict().items())


def test_checkpoint_reader_refuses_other_globals(tmp_path):
    path = tmp_path / "evil.pt"
    path.write_bytes(pickle.dumps(print, protocol=2))
    with pytest.raises(pickle.UnpicklingError):
        read_legacy(path)


def test_score_ignores_unannotated_channels():
    truth = pd.DataFrame({"channel": ["a", "a"], "time_s": [1.0, 2.0]})
    found = pd.DataFrame({"channel": ["a", "a", "b"], "time_s": [1.05, 3.0, 1.0]})
    result = score(truth, found)
    assert (result["precision"], result["sensitivity"], result["f1"]) == (0.5, 0.5, 0.5)


def test_spike_rate_includes_silent_channels():
    events = pd.DataFrame({"channel": ["a", "a"], "time_s": [1.0, 2.0]})
    assert spike_rate(events, ["a", "b"], 60).tolist() == [2.0, 0.0]


def test_rank_correlation_over_channels():
    truth = pd.DataFrame({"channel": ["a", "a", "b"], "time_s": [1.0, 2.0, 3.0]})
    found = pd.DataFrame({"channel": ["a"] * 5 + ["b"] * 2, "time_s": np.arange(7.0)})
    assert rank_correlation(truth, found, ["a", "b", "c"]) == pytest.approx(1.0)
    assert rank_correlation(truth, found.iloc[:0], ["a", "b", "c"]) == 0.0
    assert np.isnan(rank_correlation(truth, found, ["a", "b"]))
