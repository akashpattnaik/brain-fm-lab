"""Cache what the baselines need: atlas regions, Janca detections and band power.

Everything is recomputed on each call; `dvc repro` skips the stage when nothing changed.
Usage: uv run python scripts/build_hup_features.py   (or `uv run dvc repro`)
"""

from pathlib import Path

import hydra
import mne
import pandas as pd
from brainfm.data import hup, regions
from brainfm.data.config import dataset_config
from brainfm.eval.features import band_power
from brainfm.eval.spikes.janca import detect
from omegaconf import DictConfig, OmegaConf
from safetensors.numpy import save_file


def region_table(contacts: pd.DataFrame, aparc_aseg: Path) -> pd.DataFrame:
    kept = contacts[contacts["included"]]
    names, distance = regions.assign(kept[["x", "y", "z"]].to_numpy(float), aparc_aseg)
    return kept[["subject", "contact"]].assign(region=names, grey_distance_mm=distance)


def recording_features(raw: mne.io.BaseRaw, line_freq: float, threshold: float):
    """Spike events and band power of one common-average-referenced recording."""
    x, sfreq = raw.get_data(), raw.info["sfreq"]
    events = detect(x, sfreq, raw.ch_names, line_freq, threshold)
    notched = mne.filter.notch_filter(x, sfreq, line_freq, verbose="error")
    return events, band_power(notched, sfreq).astype("float32")


@hydra.main(version_base=None, config_path="../conf", config_name="config")
def main(cfg: DictConfig) -> None:
    data = dataset_config(cfg.dataset)
    root, derived = Path(data.root), Path(data.derived)
    detector = OmegaConf.load(Path(__file__).parents[1] / "conf" / "model" / "spike_janca.yaml")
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
        events, bands = recording_features(raw, data.line_freq, detector.threshold)
        events.to_parquet(event_file, index=False)
        save_file(
            {"power": bands},
            power_file,
            metadata={"contacts": ",".join(raw.ch_names), "window_s": "8", "reference": "car"},
        )
        print(name, len(events), flush=True)


if __name__ == "__main__":
    main()
