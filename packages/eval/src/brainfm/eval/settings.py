"""The settings that shape cached features, saved beside them and checked before use."""

import json
from pathlib import Path

from omegaconf import DictConfig

from brainfm.data.config import dataset_config, preprocess_config

FILE = "features.json"


def feature_settings(cfg: DictConfig) -> dict:
    if cfg.detector.name != "spike_janca":
        raise ValueError("features are built with Janca only (ADR 0009)")
    preprocess = preprocess_config(cfg.preprocess)
    return {
        "detector": cfg.detector.name,
        "threshold": float(cfg.detector.threshold),
        "line_freq": float(dataset_config(cfg.dataset).line_freq),
        "reference": preprocess.reference,
        "window_s": preprocess.window_s,
    }


def write_settings(cfg: DictConfig, derived: Path) -> None:
    (derived / FILE).write_text(json.dumps(feature_settings(cfg), indent=2) + "\n")


def check_settings(cfg: DictConfig, derived: Path) -> None:
    built = json.loads((derived / FILE).read_text())
    if built != feature_settings(cfg):
        raise ValueError(f"cached features were built with {built}; run `dvc repro`")
