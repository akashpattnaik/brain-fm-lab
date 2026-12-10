"""Fetch the interictal recordings of chosen HUP patients (OpenNeuro ds004100, CC0).

Files come from OpenNeuro's public S3 bucket into data/hup/ds004100/. Existing files of the
right size are kept.

Usage: uv run python scripts/download_hup.py                 # every patient in participants.tsv
       uv run python scripts/download_hup.py sub-HUP060 ...  # chosen patients
"""

import re
import sys
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

BUCKET = "https://s3.amazonaws.com/openneuro.org"
DATASET = "ds004100"
ROOT = Path("data/hup") / DATASET
TOP_LEVEL = ("participants.tsv", "dataset_description.json", "README", "CHANGES")


def listing(prefix: str) -> list[tuple[str, int]]:
    found, token = [], ""
    while True:
        query = f"{BUCKET}?list-type=2&prefix={prefix}{token}"
        page = urllib.request.urlopen(query, timeout=60).read().decode()
        found += [
            (k, int(s)) for k, s in re.findall(r"<Key>(.*?)</Key>.*?<Size>(\d+)</Size>", page)
        ]
        more = re.search(r"<NextContinuationToken>(.*?)</NextContinuationToken>", page)
        if not more:
            return found
        token = "&continuation-token=" + urllib.parse.quote(more.group(1), safe="")


def fetch(key: str, size: int) -> None:
    path = ROOT / key.removeprefix(f"{DATASET}/")
    if not path.resolve().is_relative_to(ROOT.resolve()):
        raise ValueError(f"refusing path outside {ROOT}: {key}")
    if path.exists() and path.stat().st_size == size:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    urllib.request.urlretrieve(f"{BUCKET}/{urllib.parse.quote(key)}", path)


def main(subjects: list[str]) -> None:
    for name in TOP_LEVEL:
        for key, size in listing(f"{DATASET}/{name}"):
            fetch(key, size)
    if not subjects:
        rows = (ROOT / "participants.tsv").read_text().splitlines()[1:]
        subjects = [row.split("\t")[0].strip() for row in rows if row]
    with ThreadPoolExecutor(max_workers=8) as pool:
        for subject in subjects:
            # interictal recordings and their sidecars, plus the per-subject electrode files
            wanted = [
                (key, size)
                for key, size in listing(f"{DATASET}/{subject}/")
                if any(part in key for part in ("task-interictal", "electrodes", "coordsystem"))
            ]
            list(pool.map(lambda item: fetch(*item), wanted))
            print(subject, flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
