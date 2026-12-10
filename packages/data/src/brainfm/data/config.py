"""Structured configs for the dataset and preprocess groups under conf/."""

from dataclasses import dataclass

from omegaconf import DictConfig, OmegaConf


@dataclass
class DatasetConfig:
    name: str
    root: str  # raw BIDS folder, read only
    derived: str  # tables and caches
    split: str  # patient split manifest, kept in git
    label: str  # contact column to predict
    line_freq: float
    inner_folds: int
    split_seed: int


@dataclass
class PreprocessConfig:
    name: str
    reference: str  # only "car" is implemented
    window_s: float


def dataset_config(cfg: DictConfig) -> DatasetConfig:
    return OmegaConf.to_object(OmegaConf.merge(OmegaConf.structured(DatasetConfig), cfg))


def preprocess_config(cfg: DictConfig) -> PreprocessConfig:
    return OmegaConf.to_object(OmegaConf.merge(OmegaConf.structured(PreprocessConfig), cfg))
