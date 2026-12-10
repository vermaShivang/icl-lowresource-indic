# Experiment log

Newest first. One entry per working session: what ran, what it showed, what changed.

## 2026-12-10 — Repository set up (Phase 0 started)

- Created configs for languages, models, labels and the Phase 1 replication.
- Wrote the library (`src/icl`), scripts for coverage, fertility and ICL runs, and unit tests (8 passing).
- Smoke-tested `run_icl.py` end to end with fake data and a fake scorer: logging, per-item predictions and bootstrap CIs work.
- Confirmed SIB-200 on Hugging Face has an `awa_Deva` folder; other target languages not yet checked.
- **Nothing has run on real models yet.** Next: `check_coverage.py`, then the Phase 1 smoke test on a Colab GPU.
