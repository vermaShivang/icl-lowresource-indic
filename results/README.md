# Results

| File | Written by | Contents |
|---|---|---|
| `coverage.csv` | `scripts/check_coverage.py` | Which languages SIB-200 has, with split sizes |
| `fertility.csv` | `scripts/fertility.py` | Tokens per word and characters per token, per model × language |
| `runs.csv` | `scripts/run_icl.py` | One row per (model, language, k, strategy, seed) run |
| `preds/<run_id>.csv` | `scripts/run_icl.py` | Per-item gold label, prediction and all label scores |

## `runs.csv` columns

| Column | Meaning |
|---|---|
| `ts`, `git_sha` | UTC time and commit of the code that produced the row |
| `run_id` | `<phase>__<model>__<lang>__k<k>__<strategy>__s<seed>` |
| `k` | Demos **per class** (k = 2 → 14 demos for 7 labels) |
| `demo_lang`, `label_lang` | Language the demos came from; language of the label words |
| `norm` | `sum` or `mean` of label token log-probs |
| `f1`, `f1_lo`, `f1_hi` | Macro F1 and its 95% bootstrap interval over test items |
| `acc`, `majority_f1` | Accuracy; macro F1 of always predicting the most frequent label |
| `top_pred`, `top_share` | Most frequent prediction and its share; above 0.9 means near-constant output, check the run |
| `avg_tok`, `over_ctx` | Mean prompt length in tokens; items whose prompt exceeded the context window |

Rows are appended, never overwritten. Re-running a config adds new rows; filter by `ts` or `git_sha`.

## Phase 2 and 3 additions

| File / column | Meaning |
|---|---|
| `fertility.csv` | Adds `demo_tok` (tokens per formatted demo), `prompt_k1/k2/k4` (estimated prompt tokens), `ctx`, `max_k` (demos per class that fit) |
| `smoke.csv` | Smoke-test runs (28 sentences); kept out of `runs.csv` |
| `summary_rq1.csv` … `summary_rq3.csv` | Pivot tables written by `scripts/summarize.py` |
| `strategy` | `none` (0-shot, Phase 3), `random` (test language), `hindi`, `english`, `mixed` (Hindi + English), `retrieved` (most similar per class). Phase 1 0-shot rows say `random`. |
| `secs` | Wall-clock seconds for the run |

Phase 3 run ids add label language and calibration: `p3__<model>__<lang>__k<k>__<strategy>__<label_lang>__<calib>__s<seed>`. The runner skips any run id already logged with the same `n`.

## Fast mode

| File / value | Meaning |
|---|---|
| `phase = p3_fast` | Runs from `scripts/run_icl_fast.py` (fixed demo order per seed, cached prefix); never compare directly with `p3` without noting the order difference |
| `smoke_fast.csv` | Fast-mode smoke test, same settings as `smoke.csv` |
| `summary_rq*_fast.csv` | Summaries of `p3_fast` runs |

## Batch calibration

| File / value | Meaning |
|---|---|
| `batch_calib_fast.csv` | `scripts/batch_calib.py` output: one row per fast run, recomputed from saved scores; same columns as `runs.csv`, run ids end in `__bc` |
| `calib = bc` | Batch calibration of uncalibrated scores |
| `calib = cf+bc` | Batch calibration of N/A-calibrated scores (equal to `bc` for fixed demos) |
| `summary_rq*_bc.csv` | Batch-calibrated summaries |

## Phase 3 significance tests

`paired_p3.csv` (`scripts/paired_p3.py`): paired bootstrap for RQ1 (k vs 0-shot), CAL (batch vs no calibration), RQ2 (demo source vs random) and RQ3 (Hindi vs English labels). One row per language plus a `mean of N` row; `delta`, 95% CI (`lo`, `hi`), `sig` = `*` when the CI excludes 0; `seeds_a` / `seeds_b` = seeds averaged on each side. No multiple-comparison correction.

## Figures

`figures/p3_fig*.png`: Phase 3 presentation figures, drawn by `notebooks/05_phase3_presentation.ipynb` from `runs.csv`, `batch_calib_fast.csv` and `paired_p3.csv` (seeds 42, 3, 4). Sized for a 16:9 slide.
