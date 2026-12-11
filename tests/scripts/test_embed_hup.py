import json

import mne
import numpy as np
import pytest
import torch
from safetensors import safe_open


def test_only_full_windows(load_script):
    module = load_script("embed_hup")
    raw = mne.io.RawArray(np.zeros((1, 300 * 256 - 10)), mne.create_info(["a"], 256, "seeg"))
    starts = module.window_starts(raw, 8.0)
    assert (len(starts), starts[-1]) == (37, 288.0)


def test_saves_half_precision_with_contact_names(load_script, tmp_path):
    module = load_script("embed_hup")
    path = tmp_path / "v" / "r.safetensors"
    module.save_embedding(path, torch.ones(2, 1, 4), ["a"])
    with safe_open(path, framework="pt") as f:
        assert json.loads(f.metadata()["contacts"]) == ["a"]
        assert f.get_tensor("embedding").dtype == torch.float16
    with pytest.raises(ValueError):
        module.save_embedding(path, torch.full((1, 1, 1), float("nan")), ["a"])
