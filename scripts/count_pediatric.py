"""Which ds005398 subjects can each test of ADR 0016 use? Reads label tables only, no signals.

Fetch the tables (a few MB) with:
    git clone --depth 1 --filter=blob:none --no-checkout \
        https://github.com/OpenNeuroDatasets/ds005398.git data/pediatric/ds005398
    git -C data/pediatric/ds005398 sparse-checkout set --no-cone \
        /participants.tsv '*_channels.tsv' '*_electrodes.tsv'
    git -C data/pediatric/ds005398 checkout

Usage: uv run python scripts/count_pediatric.py
"""

import argparse
import re
from pathlib import Path

import pandas as pd


def clean(name: str) -> str:
    """Contact name without the export's `POL `/`EEG ` prefix and reference suffix."""
    return re.sub(r"^(POL|EEG) |-(AV|Ref|REF)$", "", name).strip()


def read(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, sep="\t", dtype=str, keep_default_na=False, encoding="utf-8-sig")


def eligibility(root: Path) -> pd.DataFrame:
    """One row per subject: what survives the exclusions and which tests it enters."""
    rows = []
    for person in read(root / "participants.tsv").itertuples(index=False):
        folder = root / person.participant_id
        channels = read(next(folder.rglob("*_channels.tsv")))
        electrodes = read(next(folder.rglob("*_electrodes.tsv")))
        xyz = electrodes[["x", "y", "z"]].apply(pd.to_numeric, errors="coerce")
        placed = set(electrodes["name"][xyz.notna().all(axis=1)])
        names = channels["name"].map(clean)
        bipolar = names.str.contains("-").mean() > 0.5
        flag = {c: pd.to_numeric(channels[c], errors="coerce") for c in ("soz", "resection", "bad")}
        used = (
            (channels["status"] != "bad")
            & (flag["bad"] != 1)
            & (names.isin(placed) | channels["name"].isin(placed))
        )
        soz = used & (flag["soz"] == 1)
        resected = used & (flag["resection"] == 1)
        spared = used & (flag["resection"] == 0)
        free = {"1": True, "0": False}.get(person.Engel_Class1)
        usable = not bipolar and used.any()
        rows.append(
            {
                "subject": person.participant_id,
                "site": "UCLA" if "UCLA" in person.participant_id else "Detroit",
                "excluded": "bipolar montage" if bipolar else "" if usable else "no positions",
                "contacts": int(used.sum()),
                "soz": int(soz.sum()),
                "resected": int(resected.sum()),
                "spared": int(spared.sum()),
                "seizure_free": "" if free is None else int(free),
                "channel_test": bool(usable and free and soz.any() and (spared & ~soz).any()),
                "outcome_test": bool(
                    usable and free is not None and resected.any() and spared.any()
                ),
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("data/pediatric/ds005398"))
    parser.add_argument(
        "--out", type=Path, default=Path("docs/benchmarks/pediatric-eligibility.csv")
    )
    args = parser.parse_args()
    table = eligibility(args.root)
    table.to_csv(args.out, index=False)
    outcome = table[table["outcome_test"]]
    print(table.groupby("site")[["channel_test", "outcome_test"]].sum())
    print(
        "outcome test, seizure-free (1) and not (0):",
        outcome["seizure_free"].value_counts().to_dict(),
    )
    print("excluded:", table["excluded"][table["excluded"] != ""].value_counts().to_dict())


if __name__ == "__main__":
    main()
