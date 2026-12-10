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
