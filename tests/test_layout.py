"""Every Python file with code has its own test file, in a mirrored place.

packages/<pkg>/src/brainfm/<pkg>/a/b.py  ->  packages/<pkg>/tests/a/test_b.py
scripts/b.py                             ->  tests/scripts/test_b.py
Package markers (`__init__.py`) are exempt; test_namespace.py covers the imports.
"""

from pathlib import Path


def expected_tests(root: Path) -> dict[Path, Path]:
    pairs = {}
    for package in sorted((root / "packages").iterdir()):
        source = package / "src" / "brainfm" / package.name
        for module in source.rglob("*.py"):
            if module.name != "__init__.py":
                where = module.relative_to(source).parent
                pairs[module] = package / "tests" / where / f"test_{module.name}"
    for script in (root / "scripts").glob("*.py"):
        pairs[script] = root / "tests" / "scripts" / f"test_{script.name}"
    return pairs


def test_every_module_and_script_has_a_test(pytestconfig):
    pairs = expected_tests(pytestconfig.rootpath)
    assert pairs
    missing = [str(source) for source, test in pairs.items() if not test.exists()]
    assert not missing
