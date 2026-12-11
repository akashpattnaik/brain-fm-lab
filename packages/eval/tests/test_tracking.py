import pandas as pd
from brainfm.eval import tracking


def test_provenance_pins_code_and_data(pytestconfig):
    record = tracking.provenance(pytestconfig.rootpath, "docs/benchmarks")
    assert len(record["git_sha"]) == 40
    assert "data/hup/ds004100" in record["data_md5"]
    assert record["packages"]["numpy"]
    assert isinstance(record["stale_stages"], list)


def test_disabled_run_uploads_nothing(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    tracking.log_run({"seed": 0}, {"auroc": 0.5}, {"t": pd.DataFrame({"a": [1]})}, "disabled")
