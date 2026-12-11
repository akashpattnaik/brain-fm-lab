"""The settings that shape cached features, saved beside them and checked before use."""

import json
from dataclasses import dataclass
from pathlib import Path

from omegaconf import DictConfig, OmegaConf

from brainfm.data.config import dataset_config, preprocess_config
from brainfm.models.ubm import model_config, variant_names

FILE = "features.json"


@dataclass
class DetectorConfig:
    name: str
    threshold: float | None = None  # Janca
    weights_dir: str | None = None  # AiED
    device: str | None = None  # AiED


def detector_config(cfg: DictConfig) -> DetectorConfig:
    return OmegaConf.to_object(OmegaConf.merge(OmegaConf.structured(DetectorConfig), cfg))


def feature_settings(cfg: DictConfig) -> dict:
    detector = detector_config(cfg.detector)
    if detector.name != "spike_janca" or detector.threshold is None:
        raise ValueError("features are built with Janca only (ADR 0009)")
    preprocess = preprocess_config(cfg.preprocess)
    return {
        "detector": detector.name,
        "threshold": detector.threshold,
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


def check_embeddings(cfg: DictConfig, derived: Path) -> None:
    model = model_config(cfg.model)
    wanted = {
        "revision": model.revision,
        "variants": variant_names(model.controls, list(cfg.seeds)),
        "window_s": preprocess_config(cfg.preprocess).window_s,
    }
    built = json.loads((derived / "embeddings" / "settings.json").read_text())
    if built != wanted:
        raise ValueError(f"cached embeddings were built with {built}; run `dvc repro`")
