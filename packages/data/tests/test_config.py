import pytest
from brainfm.data.config import dataset_config, preprocess_config
from omegaconf import OmegaConf
from omegaconf.errors import ConfigKeyError


def test_repo_configs_match_the_schemas(pytestconfig):
    conf = pytestconfig.rootpath / "conf"
    data = dataset_config(OmegaConf.load(conf / "dataset" / "hup.yaml"))
    assert (data.name, data.split_seed) == ("hup", 0)
    assert preprocess_config(OmegaConf.load(conf / "preprocess" / "car.yaml")).reference == "car"


def test_unknown_key_is_rejected():
    with pytest.raises(ConfigKeyError):
        preprocess_config(OmegaConf.create({"name": "x", "referance": "car"}))


def test_unsupported_preprocessing_is_rejected():
    with pytest.raises(ValueError):
        preprocess_config(OmegaConf.create({"name": "x", "reference": "bipolar", "window_s": 8.0}))
