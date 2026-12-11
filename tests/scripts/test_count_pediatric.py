import importlib.util

import pandas as pd


def load(root):
    path = root / "scripts/count_pediatric.py"
    spec = importlib.util.spec_from_file_location("count_pediatric", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def write(root, subject, names, electrodes):
    folder = root / subject / "ses-01" / "ieeg"
    folder.mkdir(parents=True)
    n = len(names)
    pd.DataFrame(
        {
            "name": names,
            "status": "good",
            "soz": ["1"] + ["0"] * (n - 1),
            "resection": ["1"] + ["0"] * (n - 1),
            "bad": "0",
        }
    ).to_csv(folder / "x_channels.tsv", sep="\t", index=False)
    pd.DataFrame({"name": electrodes, "x": "1", "y": "2", "z": "3"}).to_csv(
        folder.parent / "x_electrodes.tsv", sep="\t", index=False
    )


def test_prefixed_names_match_and_bipolar_subjects_are_excluded(tmp_path, pytestconfig):
    script = load(pytestconfig.rootpath)
    pd.DataFrame(
        {"participant_id": ["sub-UCLA01", "sub-UCLA02"], "Engel_Class1": ["1", "0"]}
    ).to_csv(tmp_path / "participants.tsv", sep="\t", index=False)
    write(tmp_path, "sub-UCLA01", ["POL G1", "POL G2", "POL G3"], ["G1", "G2", "G3"])
    write(tmp_path, "sub-UCLA02", ["LA1-LA2", "LA2-LA3"], ["LA1", "LA2", "LA3"])
    table = script.eligibility(tmp_path).set_index("subject")
    assert table.loc["sub-UCLA01", "contacts"] == 3 and table.loc["sub-UCLA01", "channel_test"]
    assert table.loc["sub-UCLA02", "excluded"] == "bipolar montage"
    assert not table.loc["sub-UCLA02", "outcome_test"]
    assert script.clean("A1-AV") == "A1" and script.clean("EEG C3-Ref") == "C3"
