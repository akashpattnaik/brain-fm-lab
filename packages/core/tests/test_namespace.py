import importlib

import pytest


@pytest.mark.parametrize("name", ["core", "data", "models", "eval", "bench"])
def test_namespace_package_imports(name):
    importlib.import_module(f"brainfm.{name}")
