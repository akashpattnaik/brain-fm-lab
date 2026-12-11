import sys

import pytest


@pytest.fixture
def module(load_script, pytestconfig):
    sys.path.insert(0, str(pytestconfig.rootpath / "scripts"))  # it imports the scripts beside it
    return load_script("write_within_splits")


def test_manifest_has_every_subject_once_per_repeat(module):
    subjects = [f"sub-HUP{i:03d}" for i in range(10)]
    found = module.manifest(subjects, subjects[:5], subjects)
    assert len(found["child_trained"]) == 3 and len(found["curves_adults"]) == 5
    assert all(sorted(fold) == subjects[:5] for fold in found["curves_children"])
