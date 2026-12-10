import pickle

import pytest
import torch
from brainfm.eval.spikes.aied_weights import fetch, read_legacy
from torchvision.models.resnet import BasicBlock, ResNet


def test_reader_matches_torch(tmp_path):
    model = ResNet(BasicBlock, [1, 1, 1, 1], num_classes=2).eval()
    path = tmp_path / "model.pt"
    torch.save(model, path, _use_new_zipfile_serialization=False)
    state, training = read_legacy(path)
    assert not training
    assert state.keys() == model.state_dict().keys()
    assert all(torch.equal(state[k], v) for k, v in model.state_dict().items())


def test_reader_refuses_other_globals(tmp_path):
    path = tmp_path / "evil.pt"
    path.write_bytes(pickle.dumps(print, protocol=2))
    with pytest.raises(pickle.UnpicklingError):
        read_legacy(path)


def test_fetch_rejects_a_different_file(tmp_path):
    (tmp_path / "model_aied.pt").write_bytes(b"not the checkpoint")
    with pytest.raises(ValueError):
        fetch(tmp_path)
