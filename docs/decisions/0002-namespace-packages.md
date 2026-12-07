# 0002: uv workspace with PEP 420 namespace packages
Status: accepted (2026-12-07)

**Context:** Want to update modules independently; model repos pin conflicting torch/numpy versions.
**Decision:** Monorepo uv workspace; packages `brainfm-{core,data,models,eval,bench}` share the `brainfm` namespace (no `__init__.py` at `brainfm/` level). Dependency direction: core <- data/models <- eval; bench uses core+data. Enforce with import-linter. Per-model dependencies as optional extras.
**Consequences:** More boilerplate (a pyproject per package). One lockfile: incompatible model pins need `[tool.uv] conflicts` or a separate venv/Colab with embeddings as the isolation boundary. If painful, collapsing to one package keeps the same import paths.
**Gotchas:** mypy `namespace_packages`+`explicit_package_bases`; pytest `--import-mode=importlib`; no stray `__init__.py`. `uv lock` resolves (139 packages); `uv sync` and tests not yet run.
