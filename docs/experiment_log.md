# Experiment log

Newest first. One entry per working session: what ran, what it showed, what changed.

## 2026-12-10 — First Phase 1 smoke test failed (NaN scores)

- Ran `run_icl.py --config configs/replication.yaml --n-test 20` on Colab T4, BLOOM-560M, float16.
- Macro F1 was 0.000–0.026 for every language, including English. These exact values (0, 0.014, 0.026) equal the macro F1 of predicting "entertainment", the first label, for every item when 0, 1 or 2 gold items are "entertainment".
- Diagnosis (to confirm with `scripts/debug_score.py`): label scores were NaN, and `np.argmax` of an all-NaN row returns 0. Likely cause: float16 overflow.
- Fixes: default dtype float32 (config key `dtype`); `score()` now raises on non-finite scores; runs log `top_pred` and `top_share` and print a warning when one label takes over 90% of predictions; new `scripts/debug_score.py`.
- Discard the rows from this run.

## 2026-12-10 — Repository set up (Phase 0 started)

- Created configs for languages, models, labels and the Phase 1 replication.
- Wrote the library (`src/icl`), scripts for coverage, fertility and ICL runs, and unit tests (8 passing).
- Smoke-tested `run_icl.py` end to end with fake data and a fake scorer: logging, per-item predictions and bootstrap CIs work.
- Confirmed SIB-200 on Hugging Face has an `awa_Deva` folder; other target languages not yet checked.
- **Nothing has run on real models yet.** Next: `check_coverage.py`, then the Phase 1 smoke test on a Colab GPU.
