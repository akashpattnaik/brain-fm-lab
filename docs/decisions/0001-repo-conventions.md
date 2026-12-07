# 0001: Repo conventions
Status: accepted (2026-12-07)

**Context:** Solo exploratory research project, many Claude sessions, limited compute.
**Decision:** Private GitHub repo; docs in-repo (ADRs, tools, cards, curated session notes); Hydra configs; W&B tracking; never commit data/secrets (gitignore + gitleaks + large-file check); CLAUDE.md carries project rules for new sessions.
**Consequences:** Every session ends with a conversation note + roadmap update. Raw transcripts are not stored (risk of leaking paths/keys).
