"""Embed every HUP interictal recording with the model and its controls (ADR 0012).

Usage: uv run python scripts/embed_hup.py   (or `uv run dvc repro`)
"""

import json
from pathlib import Path

import hydra
import numpy as np
import pandas as pd
import torch
from brainfm.data import hup
from brainfm.data.config import dataset_config, preprocess_config
from brainfm.models import ubm
from omegaconf import DictConfig
from safetensors.torch import save_file
from universal_brain import load_processor

SETTINGS = "settings.json"


def window_starts(raw, window_s: float) -> list[float]:
    """Starts of the full, non-overlapping windows."""
    return list(np.arange(int(raw.n_times / raw.info["sfreq"] // window_s)) * window_s)


def save_embedding(path: Path, values: torch.Tensor, contacts: list[str]) -> None:
    if not torch.isfinite(values).all():
        raise ValueError(f"{path.name}: non-finite embedding")
    path.parent.mkdir(parents=True, exist_ok=True)
    save_file(
        {"embedding": values.half().contiguous()}, path, metadata={"contacts": json.dumps(contacts)}
    )


@hydra.main(version_base=None, config_path="../conf", config_name="config")
def main(cfg: DictConfig) -> None:
    data = dataset_config(cfg.dataset)
    model = ubm.model_config(cfg.model)
    window_s = preprocess_config(cfg.preprocess).window_s
    root, derived = Path(data.root), Path(data.derived)
    contacts = pd.read_parquet(derived / "tables" / "contacts.parquet")
    variants = ubm.variant_names(model.controls, list(cfg.seeds))
    trained = ubm.build_encoder(model)
    encoders = {
        v: ubm.build_encoder(model, int(v.split("_")[1])) if v.startswith("untrained") else trained
        for v in variants
    }
    recordings = hup.interictal_edfs(root)
    for i, edf in enumerate(recordings, 1):
        raw = hup.load_recording(edf, contacts)
        # a new processor each time: it keeps what it has preprocessed in memory
        processor = load_processor(model.size, device="ieeg", revision=model.revision)
        inputs = processor(raw, starts=window_starts(raw, window_s), duration=window_s)
        order = ubm.shuffle_order(edf.name.split("_")[0], len(raw.ch_names))
        for variant in variants:
            values = ubm.embed(
                encoders[variant],
                ubm.alter_positions(inputs, variant, order),
                model.device,
                model.batch,
            )
            name = edf.name.removesuffix("_ieeg.edf")
            save_embedding(
                derived / "embeddings" / variant / f"{name}.safetensors", values, raw.ch_names
            )
        print(f"{i}/{len(recordings)} {name}", flush=True)
    settings = {"revision": model.revision, "variants": variants, "window_s": window_s}
    (derived / "embeddings" / SETTINGS).write_text(json.dumps(settings, indent=2) + "\n")


if __name__ == "__main__":
    main()
