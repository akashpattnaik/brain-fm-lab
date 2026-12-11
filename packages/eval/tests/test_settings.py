import json

import pytest
from brainfm.eval import settings
from omegaconf import OmegaConf
from omegaconf.errors import ConfigKeyError


def config(pytestconfig):
    conf = pytestconfig.rootpath / "conf"
    return OmegaConf.create(
        {
            "dataset": OmegaConf.load(conf / "dataset" / "hup.yaml"),
            "preprocess": OmegaConf.load(conf / "preprocess" / "car.yaml"),
            "detector": OmegaConf.load(conf / "detector" / "janca.yaml"),
        }
    )


def test_changed_settings_are_refused(tmp_path, pytestconfig):
    cfg = config(pytestconfig)
    settings.write_settings(cfg, tmp_path)
    settings.check_settings(cfg, tmp_path)
    cfg.detector.threshold = 5.0
    with pytest.raises(ValueError):
        settings.check_settings(cfg, tmp_path)


def test_unsupported_window_is_refused(pytestconfig):
    cfg = config(pytestconfig)
    cfg.preprocess.window_s = 4.0
    with pytest.raises(ValueError):
        settings.feature_settings(cfg)


def test_misspelled_detector_key_is_refused(pytestconfig):
    cfg = config(pytestconfig)
    OmegaConf.update(cfg, "detector.treshold", 5, force_add=True)
    with pytest.raises(ConfigKeyError):
        settings.feature_settings(cfg)


def test_changed_model_is_refused(tmp_path, pytestconfig):
    cfg = config(pytestconfig)
    cfg.model = OmegaConf.load(pytestconfig.rootpath / "conf" / "model" / "ubm_base.yaml")
    cfg.seeds = [0]
    (tmp_path / "embeddings").mkdir()
    built = {
        "revision": cfg.model.revision,
        "variants": ["pretrained", "blank_position", "shuffled_position", "untrained_0"],
        "window_s": 8.0,
    }
    (tmp_path / "embeddings" / "settings.json").write_text(json.dumps(built))
    settings.check_embeddings(cfg, tmp_path)
    cfg.model.revision = "other"
    with pytest.raises(ValueError):
        settings.check_embeddings(cfg, tmp_path)
