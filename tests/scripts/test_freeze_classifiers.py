import importlib.util

import numpy as np
import pandas as pd
from brainfm.data.regions import REGIONS
from brainfm.eval import frozen
from brainfm.eval.features import BAND_COLUMNS


def load(root):
    path = root / "scripts/freeze_classifiers.py"
    spec = importlib.util.spec_from_file_location("freeze_classifiers", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_freeze_saves_every_method_with_its_checksum(tmp_path, pytestconfig):
    script = load(pytestconfig.rootpath)
    rng = np.random.default_rng(0)
    subjects = [f"s{i}" for i in range(10)]
    frame = pd.DataFrame({"subject": np.repeat(subjects, 8)})
    frame["soz"] = np.tile(np.arange(8) < 2, 10)
    frame["region"] = rng.choice(REGIONS, len(frame))
    columns = ["density", "spike_z", *BAND_COLUMNS, "pretrained|0", "blank_position|0"]
    for column in columns:
        frame[column] = rng.normal(size=len(frame))
    folds = {s: [i % 5] for i, s in enumerate(subjects)}
    found = script.freeze(frame, folds, "soz", [0.1, 1.0], tmp_path)
    assert list(found) == list(frozen.METHODS)
    assert found["null_conrad"]["c"] is None
    for entry in found.values():
        frozen.load(tmp_path / entry["file"], entry["sha256"])
