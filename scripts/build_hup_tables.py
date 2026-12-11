"""Build the HUP contact, recording and patient tables and the patient split manifest.

Usage: uv run python scripts/build_hup_tables.py   (or `uv run dvc repro`)
"""

from pathlib import Path

import hydra
from brainfm.data import hup
from brainfm.data.config import dataset_config
from brainfm.data.splits import make_manifest, write_manifest
from omegaconf import DictConfig


@hydra.main(version_base=None, config_path="../conf", config_name="config")
def main(cfg: DictConfig) -> None:
    data = dataset_config(cfg.dataset)
    root, out = Path(data.root), Path(data.derived) / "tables"
    contacts = hup.contact_table(root)
    recordings = hup.recording_table(root)
    patients = hup.patient_table(root, contacts, recordings)
    out.mkdir(parents=True, exist_ok=True)
    for name, table in [("contacts", contacts), ("recordings", recordings), ("patients", patients)]:
        table.to_parquet(out / f"{name}.parquet", index=False)
    manifest = make_manifest(patients, data.label, data.folds, data.repeats, data.split_seed)
    write_manifest(manifest, Path(data.split))
    print(
        f"patients={len(patients)} recordings={len(recordings)} contacts={len(contacts)} "
        f"included={contacts['included'].sum()} soz_included={patients['n_soz_included'].sum()} "
        f"soz_dropped={patients['n_soz_dropped'].sum()} eligible={len(manifest['patients'])}"
    )


if __name__ == "__main__":
    main()
