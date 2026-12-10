# Roadmap

Status as of 2026-12-07: **Phase 0 in progress.** Scaffold and private GitHub repo done; plan v2 adopted. Environment unverified, research not started.
Full detail: [project-plan.md](project-plan.md).

## Phases
- [ ] 0. Bootstrap + research
  - [x] git, private repo, uv workspace skeleton, docs, pre-commit config
  - [ ] `uv sync`, `uv run pytest`, pre-commit clean
  - [ ] Research FMs and harnesses; ADR 0005 (harness, models, tasks, tolerance)
  - [ ] ADR 0006 (versioning tool)
- [ ] 1. Vertical slice: baselines on task 1 (includes Hydra + W&B smoke run)
- [ ] 2. Vertical slice: first FM on task 1
- [ ] 3. Full v1 grid (2 FMs x 2 tasks)
- [ ] 4. Versioning hardening
- [ ] 5. Storage study
- [ ] 6. Write-up

## Next steps
1. `uv sync`, tests, pre-commit; fix scaffold issues (packages are empty stubs, no tests yet).
2. Research the four harnesses and the candidate FMs and datasets online; fill `licenses.md`; write ADR 0005.
3. Write ADR 0006, then start Phase 1.
