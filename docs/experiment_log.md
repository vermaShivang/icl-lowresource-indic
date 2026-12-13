# Experiment log

Newest first. One entry per working session: what ran, what it showed, what changed.

## 2026-12-13 — Phase 3 fast runs complete (RQ1–RQ3) with paired bootstrap tests

796 fast-mode runs (`p3_fast`): BLOOM-560M, Qwen2.5-1.5B, Sarvam-1 (2B), Qwen2.5-3B; seeds 42, 3, 4 (BLOOM also seed 1, excluded below); n = 204 per language; no prompt over the context window. Batch calibration recomputed post hoc (`results/batch_calib_fast.csv`). Tests: `scripts/paired_p3.py` → `results/paired_p3.csv` (paired bootstrap over items, 1,000 resamples; mean over languages and per language). 68 comparisons, no multiple-comparison correction: treat CIs that only just exclude 0 as weak.

**RQ1 — mean macro F1 over 7 languages (seeds 42/3/4)**

| Model | Calibration | 0-shot | k = 1 | k = 2 | k = 4 |
|---|---|---|---|---|---|
| BLOOM-560M | none | 0.337 | 0.061 | 0.108 | 0.094 |
| BLOOM-560M | batch | 0.491 | 0.242 | 0.542 | 0.609 |
| Qwen2.5-1.5B | none | 0.700 | 0.700 | 0.706 | 0.728 |
| Qwen2.5-1.5B | batch | 0.687 | 0.659 | 0.687 | 0.696 |
| Sarvam-1 | none | 0.690 | 0.664 | 0.729 | 0.779 |
| Sarvam-1 | batch | 0.765 | 0.776 | 0.775 | 0.783 |
| Qwen2.5-3B | none | 0.736 | 0.757 | 0.766 | 0.791 |
| Qwen2.5-3B | batch | 0.756 | 0.769 | 0.771 | 0.779 |

Change vs 0-shot, mean over 7 languages [95% CI]:
- BLOOM-560M: uncalibrated and N/A-calibrated few-shot lower at every k (−0.12 to −0.31, all significant). Batch-calibrated k = 2 +0.050 [0.026, 0.074], k = 4 +0.118 [0.093, 0.145] (significant in all 7 languages); k = 1 −0.249.
- Qwen2.5-1.5B: uncalibrated k = 4 +0.028 [0.005, 0.048]; N/A-calibrated k = 2/4 +0.05/+0.06; batch-calibrated no gain (k = 4 +0.008, n.s.).
- Sarvam-1: uncalibrated k = 4 +0.088 [0.069, 0.110]; N/A-calibrated +0.10 to +0.13 (its N/A-calibrated 0-shot is low, 0.637); batch-calibrated no significant gain.
- Qwen2.5-3B: uncalibrated k = 4 +0.054 [0.036, 0.072]; N/A calibration makes few-shot worse (−0.03 to −0.06); batch-calibrated k = 4 +0.023 [0.007, 0.040].
- Batch vs no calibration: large gain for BLOOM (+0.15 at 0-shot, +0.52 at k = 4), +0.075 for Sarvam-1 at 0-shot, none or slightly negative for the Qwen models.
- Per-language effects for the three larger models are mostly not significant on their own (n = 204); the mean over languages is where they show.
- Target languages sit close to Hindi: e.g. Qwen2.5-3B uncalibrated k = 4: Hindi 0.79, Bhojpuri 0.76, Maithili 0.79, Magahi 0.81, Awadhi 0.77, Chhattisgarhi 0.78.

**RQ2 — demo source vs same-language random demos, k = 2 (Qwen2.5-1.5B, Sarvam-1)**
- Qwen2.5-1.5B, N/A-calibrated: English demos −0.147 [−0.166, −0.130]; retrieved +0.056 [0.039, 0.072]; Hindi −0.005 (n.s.); mixed −0.016 (weak). Batch-calibrated: only retrieved differs, +0.041 [0.025, 0.057].
- Sarvam-1: no demo source differs meaningfully (all within ±0.016).
- Hindi demos are no better than demos in the target language.

**RQ3 — Hindi vs English label words**
- Qwen2.5-1.5B: Hindi labels much worse: 0-shot −0.40 (N/A) / −0.33 (batch); k = 2 −0.20 / −0.16; significant in all 7 languages.
- Sarvam-1: small effects: 0-shot +0.013 (n.s., N/A) / −0.058 (batch); k = 2 −0.036 / −0.024.

**Takeaways (fast mode, to be checked in standard mode):** the few-shot drop is specific to the weakest model and mostly a calibration effect; for 1.5–3B models a few demos help a little; the best calibration depends on the model; Sarvam-1 (2B, Indic) matches Qwen2.5-3B and is robust to demo source and label language; Hindi label words hurt Qwen2.5-1.5B badly.

## 2026-12-12 — BLOOM-560M fast RQ1: recency bias, and batch calibration reverses the few-shot drop

Fast mode (`p3_fast`), BLOOM-560M, 7 languages, k = 0/1/2/4, seeds 42 and 1, n = 204. Safety check max |fast − full| ≤ 0.0004 at every k; calibrated 0-shot reproduces Phase 1 exactly.

- **Uncalibrated:** 90–100% of predictions are "travel" or "geography" at k ≥ 1; mean F1 0.05–0.11 (0-shot 0.34).
- **N/A calibration:** predictions shift to "sports" (37–95% share). Every fast prompt ends with a "sports" demo: in Python's shuffle of our label-major demo list, the last label of a seed is identical at k = 1, 2, 4 (100% of 2,000 simulated seeds), and seeds 42 and 1 both happen to end with "sports" (≈1/7 chance each; labels are uniform across seeds). Recency bias that N/A calibration does not remove.
- **Batch calibration** (post hoc, `scripts/batch_calib.py`; subtract each label's mean score over the run's test inputs). Mean macro F1 over 7 languages:

| Setting | 0-shot | k = 1 | k = 2 | k = 4 |
|---|---|---|---|---|
| Fast, uncalibrated | 0.337 | 0.048 | 0.076 | 0.111 |
| Fast, N/A calibration | 0.400 | 0.093 | 0.308 | 0.302 |
| Fast, batch calibration | 0.491 | 0.273 | 0.525 | 0.607 |
| Standard (Phase 1), batch calibration | 0.491 | – | 0.248 | – |

- Batch-calibrated, change vs batch-calibrated 0-shot per language: k = 4 is higher in all 7 (+0.07 to +0.15); k = 2 is about level (−0.005 to +0.12; Hindi and Magahi ≈ 0); k = 1 is lower in all 7 (−0.16 to −0.25).
- In standard mode each sentence has its own demo order and so its own bias, which one batch mean cannot remove; there batch calibration does not help (k = 2: 0.248).
- Interpretation (tentative: one model, two seeds sharing a last label): much of BLOOM's few-shot drop comes from order-dependent bias, not from failing to use the demos.
- Caveats: batch calibration uses unlabelled test inputs and assumes roughly balanced classes (SIB-200 test: 8–25% per class). For fixed demos, `cf+bc` equals `bc` exactly (checked: 49 pairs, max difference 0).
- Decisions: remaining fast runs use seeds 42, 3, 4 (last demo labels sports, health, politics); notebook 04 adds batch-calibrated summaries. Fast code before this change is tagged `phase3-fast-v1-before-batch-calibration` (commit `b5618dd`).

## 2026-12-11 — Fast-mode smoke test: identical scoring, ~65x faster

- `results/smoke_fast.csv` vs `results/smoke.csv` (Qwen2.5-1.5B, T4, 28 sentences, English/Hindi/Bhojpuri): safety check max |fast − full| = 0.00003–0.00005; 0-shot F1 identical in all 6 rows. Total time 149 min standard vs about 2.3 min fast.
- At k > 0, fast minus standard F1 ranges −0.16 to +0.10 (mean about −0.02): the demo-order difference, large at n = 28.
- transformers 5.x on Colab warned that `past_key_values` is deprecated (removed in 5.40) in favour of `cache`. `src/icl/fast.py` now picks whichever argument the installed version takes and reads the cache under either name; standard mode never passes a cache and is unaffected.

## 2026-12-11 — Standard smoke test too slow; fast mode added alongside

- Standard smoke test (Qwen2.5-1.5B, T4, 28 sentences, 3 languages, `results/smoke.csv`): 9.0 s per sentence, 17.6 s with calibration; prompts reach ~3,400–3,500 tokens for Hindi and Bhojpuri at 4 demos per class, with CUDA out-of-memory retries. Estimated 74 h for RQ1 on one model: not feasible on 80 Colab compute units.
- Early signal (n = 28, one seed, wide intervals): Qwen2.5-1.5B 0-shot F1 0.73–0.81 vs BLOOM-560M 0.30–0.44; no BLOOM-style few-shot collapse.
- Decision: keep the standard runner unchanged for a later full run on an L4, and add `scripts/run_icl_fast.py` + `src/icl/fast.py` (fixed demo order per seed, cached prefix, calibration once per run, phase `p3_fast`) for the presentation.
- Pre-change code tagged `phase3-full-v1-complete-execution-without-any-changes` at `c025ae7` (tag created here; pushing it was blocked from this session, so it is pushed from Colab).
- Verified with 22 unit tests, including cached vs full scoring on a fake model whose cache mutates in place, and a fake-model run of every strategy. Not yet run on a real model.

## 2026-12-11 — Phase 2 and 3 code ready (not yet run on a GPU)

- `scripts/fertility.py` now also estimates prompt length at 1/2/4 demos per class and the largest k that fits each model's context.
- Phase 3 runner: demo strategies `random`, `hindi`, `english`, `mixed`, `retrieved` (multilingual-e5, top-k per class); lists of label languages and calibration settings; finished runs are skipped, so interrupted Colab sessions resume; per-run time logged; old CSV headers migrate safely.
- Configs `rq1_shots.yaml` (0/1/2/4 per class, 4 models), `rq2_demos.yaml` (demo source, k = 2, calibrated), `rq3_labels.yaml` (English vs Hindi labels). All use phase name `p3`, so a run shared by two configs runs once.
- `summarize.py` takes filters, custom pivots and `--delta` (F1 minus the matching 0-shot); on Phase 1 data it reproduces −0.353 / −0.005 for English.
- Verified here with unit tests (17 passing) and a fake-model run over every strategy; real models still to run via `notebooks/03_phase2_3_runs.ipynb`.

## 2026-12-11 — Phase 1 full run: replication confirmed; calibration helps but does not rescue few-shot

BLOOM-560M, SIB-200 full test set (n = 204 per language), English prompt and labels, 0-shot (1 run) vs 2 demos per class (seeds 42, 1, 2), with and without contextual calibration. Seed SD of F1: median 0.027, max 0.049. No prompt exceeded the context window (mean 507–696 tokens at 2 per class).

Mean macro F1 (`results/summary_p1.csv`):

| Language | 0-shot | 2/class | 0-shot, calibrated | 2/class, calibrated |
|---|---|---|---|---|
| English | **0.444** | 0.091 | 0.366 | 0.361 |
| Hindi | 0.332 | 0.160 | **0.469** | 0.240 |
| Bhojpuri | 0.302 | 0.132 | **0.394** | 0.243 |
| Maithili | 0.293 | 0.155 | **0.342** | 0.270 |
| Magahi | 0.327 | 0.138 | **0.440** | 0.244 |
| Awadhi | 0.292 | 0.136 | **0.427** | 0.265 |
| Chhattisgarhi | **0.368** | 0.130 | 0.365 | 0.255 |

Paired bootstrap, 1,000 resamples of the 204 items (`scripts/paired.py`, `results/paired_p1.csv`):

| Language | 2 vs 0, no calib. | 2 vs 0, calibrated | Calib. effect, 2-shot | Calib. effect, 0-shot |
|---|---|---|---|---|
| English | −0.353* | −0.005 | +0.271* | −0.078* |
| Hindi | −0.172* | −0.229* | +0.080* | +0.137* |
| Bhojpuri | −0.170* | −0.151* | +0.111* | +0.092* |
| Maithili | −0.138* | −0.072 (CI upper bound 0.000) | +0.114* | +0.048 |
| Magahi | −0.189* | −0.196* | +0.106* | +0.113* |
| Awadhi | −0.156* | −0.162* | +0.129* | +0.135* |
| Chhattisgarhi | −0.239* | −0.110* | +0.125* | −0.003 |

\* 95% CI excludes zero.

Findings:

1. **Replication confirmed.** Without calibration, 2 demos per class lower macro F1 in all 7 languages (−0.14 to −0.35, all significant), matching Pokharel et al.'s finding for small models.
2. **Label bias is large.** Uncalibrated runs give one label 38–94% of predictions ("geography" at 0-shot, "travel" at 2-shot); the largest gold class is 25%. Calibration brings this to 18–33%.
3. **Calibration raises 2-shot F1 in every language** (+0.08 to +0.27, all significant), but **2-shot stays below calibrated 0-shot** in Hindi and four of the five target languages. Only in English does the drop disappear (−0.005); Maithili is borderline. The pilot's candidate finding (calibration turns few-shot from harmful to helpful) is **not supported** at n = 204 with 3 seeds.
4. **Best setting:** calibrated 0-shot for Hindi, Bhojpuri, Maithili, Magahi and Awadhi; Chhattisgarhi ties between calibrated and plain 0-shot; plain 0-shot for English.
5. **Hindi transfer:** with calibrated 0-shot the five target languages score 0.34–0.44, close to Hindi's 0.47 and above English's 0.37.

Interpretation: label bias explains part of the few-shot drop but not all of it for this 560M model. Open questions for Phase 3: whether larger and newer small models (1–3B) show the same drop, whether retrieved or Hindi demos help where random same-language demos hurt, and whether fewer demos (1 per class) hurt less.

The pilot entry below (n = 28, one seed) is superseded.

## 2026-12-11 — English 2-shot collapse is label bias; calibration removes it (n = 28)

Checks on the English 2-shot "travel" 93% result:

- **Prompt format:** correct (14 demos as `Text:` / `Topic:` pairs, query ends at `Topic:`).
- **Scores:** finite; with demos, label log-probs rise to about −1.6 to −6 (vs about −8 to −16 zero-shot), so the model has picked up the label space, but one label dominates.
- **Contextual calibration (`calib: cf`):** removes the collapse.

| Language | 0-shot, none | 0-shot, cf | 2-shot, none | 2-shot, cf |
|---|---|---|---|---|
| English | 0.493 | 0.382 | 0.038 | 0.344 |
| Hindi | 0.405 | 0.434 | 0.177 | 0.320 |
| Bhojpuri | 0.261 | 0.333 | 0.086 | 0.396 |
| Maithili | 0.278 | 0.214 | 0.150 | 0.343 |
| Magahi | 0.320 | 0.285 | 0.083 | 0.369 |
| Awadhi | 0.308 | 0.364 | 0.139 | 0.324 |
| Chhattisgarhi | 0.321 | 0.290 | 0.071 | 0.289 |

- With calibration, 2-shot is at or above 0-shot for Bhojpuri, Maithili and Magahi, roughly level for Awadhi and Chhattisgarhi, and below for English and Hindi. Top-prediction share falls to 21–43%.
- **Candidate finding — not supported by the full run (see 2026-12-11 entry):** part of the "few-shot hurts small models" effect in Pokharel et al. may be label bias that calibration removes. Needs the full 204-item test set, 3 seeds and more models; intervals at n = 28 overlap heavily.
- Added `configs/p1_calib.yaml`, three seeds in both Phase 1 configs, and `scripts/summarize.py`.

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
