import importlib.util
import sys

import pandas as pd


def load(root):
    sys.path.insert(0, str(root / "scripts"))  # it imports the HUP scripts beside it
    path = root / "scripts/stream_pediatric.py"
    spec = importlib.util.spec_from_file_location("stream_pediatric", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_per_subject_files_are_assembled_into_the_feature_tables(tmp_path, pytestconfig):
    script = load(pytestconfig.rootpath)
    (tmp_path / "done").mkdir()
    for subject in ("a", "b"):
        for kind in ("contacts", "recording", "regions"):
            pd.DataFrame({"subject": [subject]}).to_parquet(tmp_path / "done" / f"{subject}.{kind}")
    script.assemble(tmp_path, ["a", "b"])
    for table in ("tables/contacts", "tables/recordings", "regions"):
        assert list(pd.read_parquet(tmp_path / f"{table}.parquet")["subject"]) == ["a", "b"]
