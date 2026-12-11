"""Features for every eligible pediatric subject, one recording on disk at a time (ADR 0016).

Computes what HUP's build and embed stages compute, with their functions, and writes the same
layout. No classifier is applied here. Interrupted runs resume at the next subject.

Usage: uv run python scripts/stream_pediatric.py experiment=headtohead
Check against HUP's cached features: add +check_hup=[sub-HUP...]
"""

import json
import shutil
import time
import traceback
from pathlib import Path

import hydra
import mne
import numpy as np
import pandas as pd
from brainfm.data import hup, pediatric
from brainfm.data.config import dataset_config, preprocess_config
from brainfm.eval import tracking
from brainfm.eval.settings import (
    PEDIATRIC_VARIANTS,
    check_pediatric,
    feature_settings,
    write_pediatric_settings,
)
from brainfm.models import ubm
from build_hup_features import recording_features, region_table
from embed_hup import save_embedding, window_starts
from omegaconf import DictConfig, OmegaConf
from safetensors import safe_open
from safetensors.numpy import save_file
from universal_brain import load_processor

VARIANTS = PEDIATRIC_VARIANTS


class Pipeline:
    """The model and settings, loaded once."""

    def __init__(self, cfg: DictConfig):
        self.model = ubm.model_config(cfg.model)
        self.window_s = preprocess_config(cfg.preprocess).window_s
        self.settings = feature_settings(cfg)
        self.encoder = ubm.build_encoder(self.model)
        self.atlas = Path(mne.datasets.fetch_fsaverage(verbose="error")) / "mri" / "aparc+aseg.mgz"

    def process(self, raw, name: str, derived: Path) -> int:
        """Spikes, band power and embeddings of one recording; returns the window count."""
        events, bands = recording_features(
            raw, self.settings["line_freq"], self.settings["threshold"], self.settings["window_s"]
        )
        (derived / "spikes" / "janca").mkdir(parents=True, exist_ok=True)
        (derived / "bandpower").mkdir(parents=True, exist_ok=True)
        events.to_parquet(derived / "spikes" / "janca" / f"{name}.parquet", index=False)
        save_file(
            {"power": bands},
            derived / "bandpower" / f"{name}.safetensors",
            metadata={"contacts": json.dumps(raw.ch_names)},
        )
        processor = load_processor(
            self.model.size, device="ieeg", revision=self.model.revision
        )  # new each time: it keeps what it has preprocessed in memory
        starts = window_starts(raw, self.window_s)
        inputs = processor(raw, starts=starts, duration=self.window_s)
        order = ubm.shuffle_order(name.split("_")[0], len(raw.ch_names))
        for variant in VARIANTS:
            values = ubm.embed(
                self.encoder,
                ubm.alter_positions(inputs, variant, order),
                self.model.device,
                self.model.batch,
            )
            save_embedding(
                derived / "embeddings" / variant / f"{name}.safetensors", values, raw.ch_names
            )
        return len(starts)


def stream_subject(pipeline: Pipeline, root: Path, derived: Path, subject: str) -> None:
    """Download, process and delete one recording. The `done` table is written last."""
    contacts = pediatric.contact_table(root, subject)
    path = pediatric.edf_path(root, subject)
    size, kind, digest = pediatric.annex_key(root, path)
    edf = derived / "download" / Path(path).name
    try:
        pediatric.download(f"{pediatric.S3}/{path}", edf, size, kind, digest)
        header = mne.io.read_raw_edf(edf, preload=False, verbose="error")
        sfreq, stem = float(header.info["sfreq"]), edf.name.removesuffix("_ieeg.edf")
        parts = pediatric.segments(header.n_times, sfreq)
        info = []
        # a long recording is treated as HUP treats several runs: one after another
        for i, (start, stop) in enumerate(parts, 1):
            whole = pediatric.load_recording(edf, contacts, start, stop)
            stretches = pediatric.signal_stretches(whole.get_data(), sfreq, pipeline.window_s)
            for j, (first, last) in enumerate(stretches, 1):
                if (first, last) == (0, whole.n_times):
                    raw = whole
                else:  # blank windows are dropped and what is left counts as separate runs
                    raw = pediatric.load_recording(edf, contacts, start + first, start + last)
                name = f"{stem}_seg-{i:03d}" + (f"-{j}" if len(stretches) > 1 else "")
                windows = pipeline.process(raw, name, derived)
                info.append(
                    {
                        "subject": subject,
                        "recording": name,
                        "sfreq": sfreq,
                        "duration_s": raw.n_times / sfreq,
                        "windows": windows,
                        "n_channels": len(raw.ch_names),
                        "median_uv": float(np.median(np.abs(raw.get_data())) * 1e6),
                        "edf_checksum": f"{kind}:{digest}",
                    }
                )
            del whole
        kept = contacts[contacts["included"]]
        (derived / "done").mkdir(exist_ok=True)
        region_table(contacts, pipeline.atlas).to_parquet(derived / "done" / f"{subject}.regions")
        pd.DataFrame(info).to_parquet(derived / "done" / f"{subject}.recording")
        kept.to_parquet(derived / "done" / f"{subject}.contacts")
    finally:
        shutil.rmtree(derived / "download", ignore_errors=True)


def assemble(derived: Path, subjects: list[str]) -> None:
    """The three tables `contact_features` reads, from the per-subject files."""
    (derived / "tables").mkdir(exist_ok=True)
    for kind, out in [
        ("contacts", derived / "tables" / "contacts.parquet"),
        ("recording", derived / "tables" / "recordings.parquet"),
        ("regions", derived / "regions.parquet"),
    ]:
        parts = [pd.read_parquet(derived / "done" / f"{s}.{kind}") for s in subjects]
        pd.concat(parts, ignore_index=True).to_parquet(out, index=False)


def check_hup(pipeline: Pipeline, hup_derived: Path, root: Path, out: Path, subjects: list[str]):
    """Run the streaming path on HUP recordings and compare with the cached stages."""
    contacts = pd.read_parquet(hup_derived / "tables" / "contacts.parquet")
    regions = pd.read_parquet(hup_derived / "regions.parquet")
    worst = {}
    for edf in hup.interictal_edfs(root):
        subject, name = edf.name.split("_")[0], edf.name.removesuffix("_ieeg.edf")
        if subject not in subjects:
            continue
        started = time.monotonic()
        pipeline.process(hup.load_recording(edf, contacts), name, out)
        spikes = [
            pd.read_parquet(d / "spikes" / "janca" / f"{name}.parquet") for d in (out, hup_derived)
        ]
        pd.testing.assert_frame_equal(*spikes)
        files = [("bandpower", "power", Path("bandpower"))]
        files += [(v, "embedding", Path("embeddings") / v) for v in VARIANTS]
        for label, key, folder in files:
            values = []
            for base in (out, hup_derived):
                with safe_open(base / folder / f"{name}.safetensors", framework="np") as f:
                    values.append(f.get_tensor(key).astype(np.float32))
            if values[0].shape != values[1].shape:
                raise ValueError(f"{name} {label}: shapes differ")
            diff = float(np.abs(values[0] - values[1]).max())
            worst[label] = max(worst.get(label, 0.0), diff)
        found = region_table(contacts[contacts["subject"] == subject], pipeline.atlas)
        expected = regions[regions["subject"] == subject]
        if list(found["region"]) != list(expected["region"]):
            raise ValueError(f"{subject}: regions differ")
        print(f"checked {name} in {time.monotonic() - started:.0f} s", flush=True)
    print("spike detections and regions identical; largest absolute differences:", worst)
    return worst


@hydra.main(version_base=None, config_path="../conf", config_name="config")
def main(cfg: DictConfig) -> None:
    base = Path(hydra.utils.get_original_cwd())
    data = dataset_config(cfg.dataset)
    derived = base / "data/derived/pediatric"
    if cfg.get("check_hup"):
        check_hup(Pipeline(cfg), base / data.derived, base / data.root,
                  base / "data/derived/pediatric-check", list(cfg.check_hup))  # fmt: skip
        return
    record = tracking.provenance(base, outputs=[])
    if record.get("git_dirty") or record.get("stale_stages"):
        raise ValueError(f"commit code and refresh data first: {record.get('stale_stages')}")
    root = base / "data/pediatric/ds005398"
    table = pd.read_csv(base / "docs/benchmarks/pediatric-eligibility.csv")
    subjects = sorted(table["subject"][table["channel_test"] | table["outcome_test"]])
    pipeline = Pipeline(cfg)
    derived.mkdir(parents=True, exist_ok=True)
    if any((derived / "done").glob("*.contacts")):
        check_pediatric(cfg, derived)  # finished subjects are skipped, so they must match
    else:
        write_pediatric_settings(cfg, derived)
    failed = {}
    for i, subject in enumerate(subjects, 1):
        if (derived / "done" / f"{subject}.contacts").exists():
            continue
        started = time.monotonic()
        for attempt in (1, 2, 3):
            try:
                stream_subject(pipeline, root, derived, subject)
                failed.pop(subject, None)
                break
            except Exception as error:  # one subject must not stop an overnight run
                failed[subject] = f"{type(error).__name__}: {error}"
                traceback.print_exc()
                time.sleep(30 * attempt)
        status = "failed" if subject in failed else "done"
        print(
            f"{i}/{len(subjects)} {subject} {status} {time.monotonic() - started:.0f} s", flush=True
        )
    done = [s for s in subjects if (derived / "done" / f"{s}.contacts").exists()]
    assemble(derived, done)
    (derived / "failed.json").write_text(json.dumps(failed, indent=2) + "\n")
    record["data_md5"]["data/derived/pediatric"] = tracking.tree_md5(derived)
    config = {**OmegaConf.to_container(cfg, resolve=True), **record, "n_patients": len(done)}
    flat = {"subjects_done": len(done), "subjects_failed": len(failed)}
    print("run:", tracking.log_run(config, flat, {}, cfg.experiment.wandb))
    print(f"FINISHED {len(done)} of {len(subjects)}; failed: {sorted(failed)}", flush=True)


if __name__ == "__main__":
    main()
