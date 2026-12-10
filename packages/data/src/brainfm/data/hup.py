"""HUP interictal data (OpenNeuro ds004100): contact, recording and patient tables, and loading.

BIDS stays the source of truth; the tables are derived from it. Fixes applied here:
coordinates are labelled metres but are millimetres, and some TSV files start with a BOM.
"""

from pathlib import Path

import mne
import numpy as np
import pandas as pd

LABELS = {"soz": "soz", "resect": "resected"}


def read_tsv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, sep="\t", encoding="utf-8-sig", na_values=["n/a"])


def interictal_edfs(root: Path) -> list[Path]:
    return sorted(root.glob("sub-*/ses-*/ieeg/*_task-interictal_*_ieeg.edf"))


def sidecar(edf: Path, suffix: str) -> Path:
    return edf.with_name(edf.name.replace("_ieeg.edf", suffix))


def parse_labels(description: object) -> set[str]:
    """`status_description` cell ("soz", "resect,soz" or empty) to label columns."""
    if pd.isna(description):
        return set()
    tokens = {t.strip() for t in str(description).split(",") if t.strip()}
    if unknown := tokens - set(LABELS):
        raise ValueError(f"unknown status_description tokens: {sorted(unknown)}")
    return {LABELS[t] for t in tokens}


def _positions(ieeg_dir: Path) -> tuple[pd.DataFrame, str]:
    (path,) = ieeg_dir.glob("*_electrodes.tsv")
    xyz = read_tsv(path).set_index("name")[["x", "y", "z"]].apply(pd.to_numeric, errors="coerce")
    xyz = xyz / 1000  # millimetres, whatever the coordsystem sidecar says
    if np.nanmax(np.abs(xyz.to_numpy())) > 0.12:
        raise ValueError(f"{path.name}: coordinates are not in millimetres")
    return xyz, "ecog" if "acq-ecog" in path.name else "seeg"


def contact_table(root: Path) -> pd.DataFrame:
    """One row per patient and contact.

    A contact is `good` only if every interictal recording of the patient marks it good, and
    carries a label if any of them does. `included` contacts are good and have a position:
    every method is run and scored on exactly these.
    """
    rows = []
    for edf in interictal_edfs(root):
        channels = read_tsv(sidecar(edf, "_channels.tsv"))
        labels = channels["status_description"].map(parse_labels)
        rows.append(
            pd.DataFrame(
                {
                    "subject": edf.name.split("_")[0],
                    "contact": channels["name"],
                    "order": range(len(channels)),
                    "good": channels["status"] == "good",
                    **{col: labels.map(lambda s, c=col: c in s) for col in LABELS.values()},
                }
            )
        )
    table = (
        pd.concat(rows)
        .groupby(["subject", "contact"], sort=False, as_index=False)
        .agg({"order": "first", "good": "min", "soz": "max", "resected": "max"})
    )
    positions = []
    for subject in table["subject"].unique():
        (ieeg_dir,) = (root / subject).glob("ses-*/ieeg")
        xyz, kind = _positions(ieeg_dir)
        positions.append(xyz.assign(subject=subject, type=kind).rename_axis("contact"))
    table = table.merge(
        pd.concat(positions).reset_index(), on=["subject", "contact"], how="left", validate="1:1"
    )
    table["type"] = table.groupby("subject")["type"].transform("first")
    table["included"] = table["good"] & table[["x", "y", "z"]].notna().all(axis=1)
    return table.sort_values(["subject", "order"], ignore_index=True)


def recording_table(root: Path) -> pd.DataFrame:
    rows = []
    for edf in interictal_edfs(root):
        raw = mne.io.read_raw_edf(edf, preload=False, verbose="error")
        if raw.ch_names != list(read_tsv(sidecar(edf, "_channels.tsv"))["name"]):
            raise ValueError(f"{edf.name}: channel names differ from channels.tsv")
        sfreq = float(raw.info["sfreq"])
        rows.append(
            {
                "subject": edf.name.split("_")[0],
                "recording": edf.name.removesuffix("_ieeg.edf"),
                "path": edf.relative_to(root).as_posix(),
                "sfreq": sfreq,
                "duration_s": raw.n_times / sfreq,
                "n_channels": len(raw.ch_names),
            }
        )
    return pd.DataFrame(rows)


def patient_table(root: Path, contacts: pd.DataFrame, recordings: pd.DataFrame) -> pd.DataFrame:
    patients = read_tsv(root / "participants.tsv").rename(columns={"participant_id": "subject"})
    patients["subject"] = patients["subject"].str.strip()  # one ID has a trailing space
    counted = contacts.assign(
        soz_included=contacts["soz"] & contacts["included"],
        soz_dropped=contacts["soz"] & ~contacts["included"],
        resected_included=contacts["resected"] & contacts["included"],
    )
    columns = ["included", "soz_included", "soz_dropped", "resected_included"]
    counts = counted.groupby("subject")[columns].sum().add_prefix("n_")
    time = recordings.groupby("subject")["duration_s"].agg(n_recordings="size", duration_s="sum")
    return patients.merge(counts.join(time).reset_index(), on="subject", how="left")


def load_recording(edf: Path, contacts: pd.DataFrame) -> mne.io.RawArray:
    """The patient's included contacts, common average referenced, with an MNI montage."""
    keep = contacts[(contacts["subject"] == edf.name.split("_")[0]) & contacts["included"]]
    names = list(keep["contact"])
    raw = mne.io.read_raw_edf(edf, preload=True, verbose="error")
    data = raw.get_data(picks=names)
    data -= data.mean(axis=0)
    info = mne.create_info(names, raw.info["sfreq"], list(keep["type"]))
    out = mne.io.RawArray(data, info, verbose="error")
    positions = keep[["x", "y", "z"]].to_numpy(float)
    montage = mne.channels.make_dig_montage(
        ch_pos=dict(zip(names, positions, strict=True)), coord_frame="mni_tal"
    )
    out.set_montage(montage, verbose="error")
    return out
