"""Fit the classifiers of ADR 0016 on all of HUP and record their checksums.

Usage: uv run dvc repro -s hup_frozen
"""

import json
from pathlib import Path

import hydra
import numpy as np
from brainfm.data.config import dataset_config
from brainfm.eval import frozen, run, tracking
from brainfm.eval.features import contact_features
from omegaconf import DictConfig, OmegaConf

STAGE = "hup_frozen"


def freeze(frame, folds: dict, label: str, cs: list[float], out: Path) -> dict:
    """Fit and save every method; returns what is recorded about each."""
    found = {}
    for method in frozen.METHODS:
        blocks = frozen.blocks_of(method, frame)
        grid = [np.inf] if method == "null_conrad" else cs
        c, auroc = frozen.choose_penalty(frame, blocks, label, folds, grid)
        name = method.replace("@", "-") + ".json"
        checksum = frozen.save(frozen.fit(frame, blocks, label, c), out / name)
        found[method] = {
            "file": name,
            "sha256": checksum,
            "c": None if np.isinf(c) else c,
            "hup_cv_auroc": round(auroc, 4),
        }
        print(f"froze {method}: C={c}, HUP cross-validated AUROC {auroc:.3f}", flush=True)
    return found


@hydra.main(version_base=None, config_path="../conf", config_name="config")
def main(cfg: DictConfig) -> None:
    root = Path(hydra.utils.get_original_cwd())
    record = tracking.provenance(root, outputs=["docs/benchmarks/frozen-classifiers.json"])
    stale = set(record.get("stale_stages") or []) - {STAGE}
    if record.get("git_dirty") or stale:
        raise ValueError(f"commit code and refresh data before freezing (stale: {stale})")
    data = dataset_config(cfg.dataset)
    exp = OmegaConf.to_object(
        OmegaConf.merge(OmegaConf.structured(run.ExperimentConfig), cfg.experiment)
    )
    derived = root / data.derived
    manifest = json.loads((root / data.split).read_text())
    subjects = sorted(manifest["patients"])
    folds = {s: manifest["patients"][s]["folds"] for s in subjects}
    frame = contact_features(derived, "all", subjects, ("pretrained", "blank_position"))
    classifiers = freeze(frame, folds, data.label, exp.cs, derived / "frozen")
    summary = {
        "trained_on": data.name,
        "subjects": len(subjects),
        "contacts": len(frame),
        "git_sha": record.get("git_sha"),
        "classifiers": classifiers,
    }
    (root / "docs/benchmarks/frozen-classifiers.json").write_text(
        json.dumps(summary, indent=2) + "\n"
    )
    flat = {f"{m}/hup_cv_auroc": v["hup_cv_auroc"] for m, v in classifiers.items()}
    config = {**OmegaConf.to_container(cfg, resolve=True), **record, "n_patients": len(subjects)}
    print("run:", tracking.log_run(config, flat, {}, exp.wandb))


if __name__ == "__main__":
    main()
