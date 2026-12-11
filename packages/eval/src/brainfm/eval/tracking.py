"""Run records in Weights & Biases: config, code version, data hashes, metrics.

Console output, source code, machine details and git remotes are not uploaded.
"""

import json
import os
import subprocess
import sys
from importlib.metadata import version
from pathlib import Path

import pandas as pd
import yaml

PACKAGES = (
    "numpy",
    "scipy",
    "pandas",
    "scikit-learn",
    "mne",
    "nibabel",
    "brainmaze-eeg",
    "safetensors",
)


def stale_stages(root: Path) -> list[str]:
    """DVC stages whose files no longer match dvc.lock."""
    done = subprocess.run(
        [sys.executable, "-m", "dvc", "status", "--json"],
        cwd=root,
        env={**os.environ, "DVC_NO_ANALYTICS": "1"},
        capture_output=True,
        text=True,
        check=True,
    )
    return sorted(json.loads(done.stdout or "{}"))


def provenance(root: Path, results: str) -> dict:
    """Git state, package versions and the data hashes pinned in dvc.lock.

    Changes under `results` (the committed result files) do not count as uncommitted code.
    """

    def git(*args: str) -> str:
        return subprocess.run(
            ["git", "-C", str(root), *args], capture_output=True, text=True, check=True
        ).stdout.strip()

    stages = yaml.safe_load((root / "dvc.lock").read_text())["stages"]
    hashes = {
        item["path"]: item["md5"]
        for stage in stages.values()
        for item in [*stage.get("deps", []), *stage.get("outs", [])]
        if item["path"].startswith("data/")
    }
    return {
        "git_sha": git("rev-parse", "HEAD"),
        "git_dirty": bool(git("status", "--porcelain", "--", ".", f":(exclude){results}")),
        "packages": {p: version(p) for p in PACKAGES},
        "data_md5": hashes,
        "stale_stages": stale_stages(root),  # empty: files match the hashes above
    }


def log_run(config: dict, summary: dict, tables: dict[str, pd.DataFrame], mode: str) -> str | None:
    """Record one run; `mode` is "online", "offline" or "disabled". Returns the run URL."""
    import wandb

    settings = wandb.Settings(
        console="off",
        save_code=False,
        disable_git=True,
        x_disable_meta=True,
        x_disable_stats=True,
    )
    with wandb.init(project="brain-fm-lab", config=config, mode=mode, settings=settings) as run:
        run.summary.update(summary)
        run.log({name: wandb.Table(dataframe=t) for name, t in tables.items()})
        return run.url
