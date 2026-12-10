# Experiment log

Newest first. One entry per working session: what ran, what it showed, what changed.

## 2026-12-10 — Phase 1 smoke test passes the gate (n = 28, 4 per class)

BLOOM-560M, float32, English prompt and labels, `calib: none`, seed 42. Macro F1 with 95% bootstrap CI:

| Language | 0-shot | 2 per class | Top prediction (0-shot / 2-shot) |
|---|---|---|---|
| English | 0.493 [0.317, 0.595] | 0.038 [0.010, 0.067] | geography 50% / travel 93% |
| Hindi | 0.405 [0.209, 0.528] | 0.177 [0.069, 0.271] | geography 43% / geography 61% |
| Bhojpuri | 0.261 [0.087, 0.404] | 0.086 [0.019, 0.146] | geography 64% / geography 54% |
| Maithili | 0.278 [0.116, 0.397] | 0.150 [0.057, 0.234] | geography 57% / travel 36% |
| Magahi | 0.320 [0.153, 0.424] | 0.083 [0.018, 0.146] | geography 61% / geography 61% |
| Awadhi | 0.308 [0.138, 0.417] | 0.139 [0.038, 0.228] | geography 68% / geography 43% |
| Chhattisgarhi | 0.321 [0.179, 0.413] | 0.071 [0.016, 0.127] | geography 50% / geography 50% |

- Gate passed: English and Hindi 0-shot are well above random (≈0.14).
- Direction matches Pokharel et al.: few-shot hurts the smallest model. Zero-shot ranks English > Hindi > Hindi-related languages.
- English 2-shot collapses to "travel" (93%); to check: prompt format, seed/order sensitivity, and whether `calib: cf` removes it.
- n = 28 gives wide intervals; conclusions wait for the full 204-item run.

## 2026-12-10 — Smoke-test F1 near zero: biased test slice, not a scoring bug

- `debug_score.py` showed float16 and float32 give finite, near-identical scores, so the earlier NaN diagnosis was **wrong**.
- Real cause: SIB-200 test rows are sorted by category, so `--n-test 20` took the first 20 rows, all "science/technology". F1 values 0, 0.014 and 0.026 are exactly 0, 1 and 2 correct predictions out of 20 single-class items.
- Second finding: zero-shot BLOOM-560M predicts "geography" for 60–90% of items, a label-prior bias. 2-shot shifts it towards "travel".
- Fixes: `--n-test` now takes a seeded, stratified sample (`prompts.sample`); `debug_score.py` and notebook 01 also sample instead of slicing. New optional `calib: cf` (contextual calibration with an "N/A" query, Zhao et al. 2021); the replication keeps `calib: none` to match Pokharel et al.
- Kept from the previous fix: float32 default, error on NaN/inf scores, `top_pred`/`top_share` logging.
- Discard all smoke-test rows so far.

## 2026-12-10 — First Phase 1 smoke test: F1 0.000–0.026 everywhere

- Ran `run_icl.py --config configs/replication.yaml --n-test 20` on Colab T4, BLOOM-560M, float16.
- First diagnosis was NaN scores from float16 overflow; disproved in the next entry.

## 2026-12-10 — Repository set up (Phase 0 started)

- Created configs for languages, models, labels and the Phase 1 replication.
- Wrote the library (`src/icl`), scripts for coverage, fertility and ICL runs, and unit tests (8 passing).
- Smoke-tested `run_icl.py` end to end with fake data and a fake scorer: logging, per-item predictions and bootstrap CIs work.
- Confirmed SIB-200 on Hugging Face has an `awa_Deva` folder; other target languages not yet checked.
- **Nothing has run on real models yet.** Next: `check_coverage.py`, then the Phase 1 smoke test on a Colab GPU.
