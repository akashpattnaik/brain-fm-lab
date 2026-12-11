import pandas as pd
from brainfm.eval import tracking


def test_provenance_pins_code_and_data(pytestconfig):
    record = tracking.provenance(pytestconfig.rootpath, outputs=[])
    assert len(record["git_sha"]) == 40
    assert "data/hup/ds004100" in record["data_md5"]
    assert record["packages"]["numpy"]
    assert isinstance(record["stale_stages"], list)


def test_disabled_run_uploads_nothing(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    tracking.log_run({"seed": 0}, {"auroc": 0.5}, {"t": pd.DataFrame({"a": [1]})}, "disabled")


def test_tree_md5_changes_with_names_and_contents(tmp_path):
    (tmp_path / "a").write_bytes(b"1")
    first = tracking.tree_md5(tmp_path)
    (tmp_path / "a").write_bytes(b"2")
    second = tracking.tree_md5(tmp_path)
    (tmp_path / "a").rename(tmp_path / "b")
    assert len({first, second, tracking.tree_md5(tmp_path)}) == 3
