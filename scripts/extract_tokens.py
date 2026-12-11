"""Keep the frozen model's 0.5 s tokens for every HUP recording (ADR 0017).

The embeddings stage averages the 16 tokens of each 8 s window; this keeps them. Each file is
checked against that stage's cached average, which ties the tokens to versioned data.

Usage: uv run python scripts/extract_tokens.py
"""

import json
from pathlib import Path

import hydra
import pandas as pd
import torch
from brainfm.data import hup
from brainfm.data.config import dataset_config, preprocess_config
from brainfm.models import ubm
from embed_hup import window_starts
from omegaconf import DictConfig
from safetensors import safe_open
from safetensors.torch import save_file
from universal_brain import load_processor

# half precision on both sides; seen differences are far smaller
TOLERANCE = 0.05


@torch.no_grad()
def embed_tokens(model, inputs: dict, device: str, batch: int) -> torch.Tensor:
    """(windows, contacts, 16, features)."""
    out = []
    windows, contacts = inputs["x"].shape[:2]
    for i in range(0, windows, batch):
        part = {k: v[i : i + batch].to(device) for k, v in inputs.items()}
        tokens = model(**part)
        out.append(tokens.reshape(len(part["x"]), contacts, ubm.PATCHES, -1).half().cpu())
    return torch.cat(out)


def check_against(tokens: torch.Tensor, cached: torch.Tensor, name: str) -> float:
    """The tokens' window average must be the cached embedding."""
    if tokens.shape[:2] + tokens.shape[3:] != cached.shape:
        raise ValueError(f"{name}: shapes differ from the cached embedding")
    worst = float((tokens.float().mean(2) - cached.float()).abs().max())
    if worst > TOLERANCE:
        raise ValueError(f"{name}: differs from the cached embedding by {worst:.3f}")
    return worst


def still_matches(out: Path, cached: Path) -> float | None:
    """The difference of an existing token file from today's embeddings, or None if stale."""
    with safe_open(out, framework="pt") as tokens, safe_open(cached, framework="pt") as f:
        if tokens.metadata()["contacts"] != f.metadata()["contacts"]:
            return None
        try:
            return check_against(tokens.get_tensor("tokens"), f.get_tensor("embedding"), out.name)
        except ValueError:
            return None


@hydra.main(version_base=None, config_path="../conf", config_name="config")
def main(cfg: DictConfig) -> None:
    data = dataset_config(cfg.dataset)
    model = ubm.model_config(cfg.model)
    window_s = preprocess_config(cfg.preprocess).window_s
    base = Path(hydra.utils.get_original_cwd())
    root, derived = base / data.root, base / data.derived
    contacts = pd.read_parquet(derived / "tables" / "contacts.parquet")
    encoder = ubm.build_encoder(model)
    recordings = hup.interictal_edfs(root)
    (derived / "tokens").mkdir(exist_ok=True)
    worst = 0.0
    for i, edf in enumerate(recordings, 1):
        name = edf.name.removesuffix("_ieeg.edf")
        out = derived / "tokens" / f"{name}.safetensors"
        cached = derived / "embeddings" / "pretrained" / f"{name}.safetensors"
        if out.exists():
            if (difference := still_matches(out, cached)) is not None:
                worst = max(worst, difference)
                continue
            print(f"{name}: tokens are out of date, extracting again", flush=True)
        raw = hup.load_recording(edf, contacts)
        processor = load_processor(model.size, device="ieeg", revision=model.revision)
        inputs = processor(raw, starts=window_starts(raw, window_s), duration=window_s)
        tokens = embed_tokens(encoder, inputs, model.device, model.batch)
        with safe_open(cached, framework="pt") as f:
            worst = max(worst, check_against(tokens, f.get_tensor("embedding"), name))
        partial = out.with_suffix(".partial")  # an interrupted write must not look finished
        save_file(
            {"tokens": tokens.contiguous()},
            partial,
            metadata={"contacts": json.dumps(raw.ch_names)},
        )
        partial.rename(out)
        print(f"{i}/{len(recordings)} {name}", flush=True)
    print(f"FINISHED; largest difference from the cached embeddings {worst:.4f}")


if __name__ == "__main__":
    main()
