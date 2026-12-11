"""Frozen Universal Brain Model embeddings and the control variants of ADR 0012."""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import torch
from omegaconf import DictConfig, OmegaConf

PATCHES = 16  # 0.5 s tokens per contact per 8 s window


@dataclass
class ModelConfig:
    name: str
    size: str
    revision: str
    device: str
    batch: int
    controls: list[str]


def model_config(cfg: DictConfig) -> ModelConfig:
    return OmegaConf.to_object(OmegaConf.merge(OmegaConf.structured(ModelConfig), cfg))


def variant_names(controls: Sequence[str], seeds: Sequence[int]) -> list[str]:
    """The trained model first, then each control; `untrained` once per seed."""
    names = ["pretrained"]
    for control in controls:
        if control == "untrained":
            names += [f"untrained_{s}" for s in seeds]
        elif control in ("blank_position", "shuffled_position"):
            names.append(control)
        else:
            raise ValueError(f"unknown control {control!r}")
    return names


def shuffle_order(subject: str, n_contacts: int) -> np.ndarray:
    """A fixed permutation per patient, shared by all of that patient's recordings."""
    number = int("".join(c for c in subject if c.isdigit()) or 0)
    return np.random.default_rng([0, number]).permutation(n_contacts)


def alter_positions(inputs: dict, variant: str, order: np.ndarray) -> dict:
    """Inputs for one variant. Columns 0-2 of `channel_positions` are x, y, z; the model
    takes zero there as an unknown position."""
    if variant not in ("blank_position", "shuffled_position"):
        return inputs
    positions = inputs["channel_positions"].clone()
    if variant == "blank_position":
        positions[..., :3] = 0.0
    else:
        positions[..., :3] = positions[:, torch.as_tensor(order), :3]
    return {**inputs, "channel_positions": positions}


def build_encoder(cfg: ModelConfig, seed: int | None = None):
    """The released encoder, or with `seed` the same architecture with random weights."""
    from neuraltrain.pretrain import encoder
    from universal_brain import checkpoints

    checkpoint, config = checkpoints.resolve(cfg.size, cfg.revision)
    random = {} if seed is None else {"load_weights": False, "random_init_seed": seed}
    return encoder.load_encoder(checkpoint, config, device="ieeg", **random).eval().to(cfg.device)


@torch.no_grad()
def embed(model, inputs: dict, device: str, batch: int) -> torch.Tensor:
    """(windows, contacts, 768): each contact's patch tokens averaged within a window."""
    out = []
    windows, contacts = inputs["x"].shape[:2]
    for i in range(0, windows, batch):
        part = {k: v[i : i + batch].to(device) for k, v in inputs.items()}
        tokens = model(**part)
        out.append(tokens.reshape(len(part["x"]), contacts, PATCHES, -1).mean(2).cpu())
    return torch.cat(out)
