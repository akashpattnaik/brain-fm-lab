import json

import pandas as pd
from omegaconf import OmegaConf


def test_writes_tables_and_manifest(load_script, bids_root, tmp_path):
    cfg = OmegaConf.create(
        {
            "seed": 7,
            "dataset": {
                "name": "hup",
                "root": str(bids_root),
                "derived": str(tmp_path / "derived"),
                "split": str(tmp_path / "split.json"),
                "label": "soz",
                "line_freq": 60.0,
                "folds": 5,
                "repeats": 3,
                "split_seed": 0,
            },
        }
    )
    load_script("build_hup_tables").main.__wrapped__(cfg)
    tables = tmp_path / "derived" / "tables"
    assert len(pd.read_parquet(tables / "contacts.parquet")) == 4
    assert len(pd.read_parquet(tables / "recordings.parquet")) == 2
    assert json.loads((tmp_path / "split.json").read_text())["seed"] == 0  # not cfg.seed
