import numpy as np
import pytest
import torch
from brainfm.models import ubm
from omegaconf import OmegaConf


def inputs():
    positions = torch.arange(2 * 4 * 6, dtype=torch.float32).reshape(1, 8, 6)[:, :4]
    return {"x": torch.zeros(1, 4, 10), "channel_positions": positions}


def test_repo_model_config(pytestconfig):
    cfg = ubm.model_config(OmegaConf.load(pytestconfig.rootpath / "conf/model/ubm_base.yaml"))
    names = ubm.variant_names(cfg.controls, [0, 1])
    assert names == [
        "pretrained",
        "blank_position",
        "shuffled_position",
        "untrained_0",
        "untrained_1",
    ]
    with pytest.raises(ValueError):
        ubm.variant_names(["nope"], [0])


def test_position_controls_touch_only_the_coordinates():
    original = inputs()
    order = np.array([1, 0, 3, 2])
    blank = ubm.alter_positions(original, "blank_position", order)["channel_positions"]
    shuffled = ubm.alter_positions(original, "shuffled_position", order)["channel_positions"]
    before = original["channel_positions"]
    assert not blank[..., :3].any()
    assert torch.equal(shuffled[0, :, :3], before[0, order.tolist(), :3])
    assert torch.equal(blank[..., 3:], before[..., 3:])
    assert torch.equal(shuffled[..., 3:], before[..., 3:])
    assert torch.equal(before, inputs()["channel_positions"])  # input left alone
    assert ubm.alter_positions(original, "pretrained", order) is original


def test_shuffle_is_fixed_per_patient():
    assert (ubm.shuffle_order("sub-HUP060", 20) == ubm.shuffle_order("sub-HUP060", 20)).all()
    assert (ubm.shuffle_order("sub-HUP060", 20) != ubm.shuffle_order("sub-HUP064", 20)).any()


def test_embed_averages_patches_per_contact():
    def model(x, channel_positions):
        windows, contacts = x.shape[:2]
        contact = torch.arange(contacts, dtype=torch.float32).repeat_interleave(ubm.PATCHES)
        return contact[None, :, None].expand(windows, -1, 3)

    out = ubm.embed(
        model, {"x": torch.zeros(5, 2, 4), "channel_positions": torch.zeros(5, 2, 6)}, "cpu", 2
    )
    assert out.shape == (5, 2, 3)
    assert out[0, :, 0].tolist() == [0.0, 1.0]
