import importlib.util

import pytest


@pytest.fixture
def load_script(pytestconfig):
    """Import scripts/<name>.py as a module."""

    def load(name: str):
        path = pytestconfig.rootpath / "scripts" / f"{name}.py"
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    return load
