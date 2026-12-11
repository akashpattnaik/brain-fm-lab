import json

import numpy as np
import pandas as pd
import pytest
from brainfm.eval import features
from safetensors.numpy import save_file


def test_density_is_higher_inside_a_cluster():
    xyz = np.array([[0, 0, 0], [0.001, 0, 0], [0.002, 0, 0], [0.05, 0, 0]])
    d = features.density(xyz)
    assert d[1] > d[3]


def test_zscore_handles_constant_columns():
    out = features.zscore(np.array([[1.0, 5.0], [3.0, 5.0]]))
    assert out.tolist() == [[-1.0, 0.0], [1.0, 0.0]]


def test_band_power_finds_the_right_band():
    t = np.arange(16 * 256) / 256
    power = features.band_power(np.sin(2 * np.pi * 10 * t)[None], 256)
    assert power.shape == (2, 1, len(features.BANDS))
    assert power[0, 0].argmax() == features.BANDS.index((8, 13))


def test_first5_pools_only_the_first_run(tmp_path):
    for sub in ("spikes/janca", "bandpower"):
        (tmp_path / sub).mkdir(parents=True)
    for run, value, times in [("r1", 1.0, [1.0, 299.0]), ("r2", 3.0, [2.0, 322.0])]:
        pd.DataFrame({"channel": ["a"] * len(times), "time_s": times}).to_parquet(
            tmp_path / "spikes" / "janca" / f"{run}.parquet"
        )
        power = np.full((40, 1, 6), value, dtype="float32")
        save_file(
            {"power": power},
            tmp_path / "bandpower" / f"{run}.safetensors",
            metadata={"contacts": json.dumps(["a"])},
        )
    runs = pd.DataFrame({"recording": ["r2", "r1"], "duration_s": [324.0, 320.0]})
    rate, power = features.pooled_signal(tmp_path, runs, ["a"], "first5")
    assert rate[0] == pytest.approx(60 / 296)  # the spike at 299 s is outside
    assert power[0, 0] == 1.0
    rate, power = features.pooled_signal(tmp_path, runs, ["a"], "all")
    # the spike at 322 s is after the last full window, so neither it nor those 4 s count
    assert (rate[0], power[0, 0]) == (pytest.approx(3 * 60 / 640), 2.0)
    with pytest.raises(ValueError):
        features.pooled_signal(tmp_path, runs, ["b"], "all")


def test_pooled_embedding(tmp_path):
    (tmp_path / "embeddings" / "v").mkdir(parents=True)
    for run, value in [("r1", 1.0), ("r2", 3.0)]:
        save_file(
            {"embedding": np.full((40, 1, 2), value, dtype="float16")},
            tmp_path / "embeddings" / "v" / f"{run}.safetensors",
            metadata={"contacts": json.dumps(["a"])},
        )
    runs = pd.DataFrame({"recording": ["r2", "r1"]})

    def pooled(pooling):
        return features.pooled_embedding(tmp_path, "v", runs, ["a"], pooling).tolist()

    assert pooled("all") == [[2.0, 2.0]]
    assert pooled("first5") == [[1.0, 1.0]]
    assert pooled("meanstd") == [[2.0, 2.0, 1.0, 1.0]]
    with pytest.raises(ValueError):
        features.pooled_embedding(tmp_path, "v", runs, ["b"], "all")
