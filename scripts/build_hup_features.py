"""Cache what the baselines need: atlas regions, Janca detections and band power.

Everything is recomputed on each call; `dvc repro` skips the stage when nothing changed.
Usage: uv run python scripts/build_hup_features.py   (or `uv run dvc repro`)
"""

import json
from pathlib import Path

import hydra
import mne
import pandas as pd
from brainfm.data import hup, regions
from brainfm.data.config import dataset_config
from brainfm.eval.features import band_power
from brainfm.eval.settings import feature_settings, write_settings
from brainfm.eval.spikes.janca import detect
from omegaconf import DictConfig
from safetensors.numpy import save_file


def region_table(contacts: pd.DataFrame, aparc_aseg: Path) -> pd.DataFrame:
    kept = contacts[contacts["included"]]
    names, distance = regions.assign(kept[["x", "y", "z"]].to_numpy(float), aparc_aseg)
    return kept[["subject", "contact"]].assign(region=names, grey_distance_mm=distance)


def recording_features(raw: mne.io.BaseRaw, line_freq: float, threshold: float, window_s: float):
    """Spike events and band power of one common-average-referenced recording."""
    x, sfreq = raw.get_data(), raw.info["sfreq"]
    events = detect(x, sfreq, raw.ch_names, line_freq, threshold)
    notched = mne.filter.notch_filter(x, sfreq, line_freq, verbose="error")
    return events, band_power(notched, sfreq, window_s).astype("float32")


@hydra.main(version_base=None, config_path="../conf", config_name="config")
def main(cfg: DictConfig) -> None:
    data = dataset_config(cfg.dataset)
    root, derived = Path(data.root), Path(data.derived)
    settings = feature_settings(cfg)  # fails on unsupported settings before any work
    contacts = pd.read_parquet(derived / "tables" / "contacts.parquet")
    fsaverage = Path(mne.datasets.fetch_fsaverage(verbose="error"))
    region_table(contacts, fsaverage / "mri" / "aparc+aseg.mgz").to_parquet(
        derived / "regions.parquet", index=False
    )
    spikes, power = derived / "spikes" / "janca", derived / "bandpower"
    spikes.mkdir(parents=True, exist_ok=True)
    power.mkdir(parents=True, exist_ok=True)
    for edf in hup.interictal_edfs(root):
        name = edf.name.removesuffix("_ieeg.edf")
        event_file, power_file = spikes / f"{name}.parquet", power / f"{name}.safetensors"
        raw = hup.load_recording(edf, contacts)
        events, bands = recording_features(
            raw, settings["line_freq"], settings["threshold"], settings["window_s"]
        )
        events.to_parquet(event_file, index=False)
        save_file(
            {"power": bands},
            power_file,
            metadata={"contacts": json.dumps(raw.ch_names)},
        )
        print(name, len(events), flush=True)
    write_settings(cfg, derived)


if __name__ == "__main__":
    main()
