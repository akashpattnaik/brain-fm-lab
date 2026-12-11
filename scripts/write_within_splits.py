"""Write the folds of the within-cohort analyses to a committed manifest (ADR 0018, 0019).

Usage: uv run python scripts/write_within_splits.py
"""

import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from child_trained import REPEATS, SPLITS, folds_by_site
from learning_curve import REPEATS as CURVE_REPEATS


def manifest(eligible: list[str], children: list[str], adults: list[str]) -> dict:
    """One fold per subject and repeat, for each analysis."""
    wanted = {
        "child_trained": (eligible, REPEATS),
        "curves_children": (children, CURVE_REPEATS),
        "curves_adults": (adults, CURVE_REPEATS),
    }
    return {
        key: [folds_by_site(sorted(subjects), r) for r in range(repeats)]
        for key, (subjects, repeats) in wanted.items()
    }


def main() -> None:
    root = Path(__file__).parents[1]
    table = pd.read_csv(root / "docs/benchmarks/pediatric-eligibility.csv")
    eligible = list(table["subject"][table["channel_test"] | table["outcome_test"]])
    contacts = pd.read_parquet(root / "data/derived/pediatric/tables/contacts.parquet")
    known = contacts[contacts["included"] & contacts["subject"].isin(eligible)]
    children = list(known["subject"][known["soz_known"]].unique())
    adults = list(json.loads((root / "splits/hup_soz.json").read_text())["patients"])
    found = manifest(eligible, children, adults)
    (root / SPLITS).write_text(json.dumps(found, indent=1, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
