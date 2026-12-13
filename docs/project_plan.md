# Project plan

Eight phases over roughly eight weeks. Each phase ends with an output; gates mark where work stops until a check passes.

## Phase 0 — Setup and scoping (week 1)

- [x] Repository, configs, logging schema, unit tests
- [x] Candidate languages and models listed (`configs/langs.yaml`, `configs/models.yaml`)
- [x] Run `scripts/check_coverage.py` and record which target languages SIB-200 has (all 7 present)
- [ ] Fill the seen/unseen table from model cards and papers (`docs/seen_unseen.md`)
- [ ] Novelty check: 30 minutes on Google Scholar and the ACL Anthology for "small models + Indic dialects + ICL"

**Output:** coverage table, verified seen/unseen table.

## Phase 1 — Replication (week 1)

- [x] Smoke test (found and fixed a sorted-test-split sampling bug)
- [x] Full run on BLOOM-560M, 3 seeds, with and without calibration (BLOOMZ-560M and XGLM-564M still optional)
- [x] Compare the 0-shot vs 2-shot trend with Pokharel et al.: few-shot hurts in all 7 languages, as they report

**Gate:** English and Hindi F1 clearly above random (≈0.14). If not, debug the pipeline before anything else.

## Phase 2 — Data analysis (weeks 1–2)

- [x] `scripts/fertility.py` extended with demo-fit estimates (prompt tokens at k = 1/2/4, max k)
- [x] Run it for BLOOM-560M, Qwen2.5 1.5B/3B, Sarvam-1
- [ ] How many demos fit in each model's context window per language

**Output:** fertility table.

## Phase 3 — Core ICL experiments (weeks 2–3) — RQ1–RQ3

- [x] Code: demo strategies (`src/icl/demos.py`), retrieval (`src/icl/retrieve.py`), resumable runner, configs `rq1_shots.yaml`, `rq2_demos.yaml`, `rq3_labels.yaml`
- [x] RQ1 runs (fast mode): shots 0, 1, 2, 4 per class, 4 models, none / N/A / batch calibration
- [x] RQ2 runs (fast mode): random (target language), Hindi, English, mixed Hindi + English, retrieved (multilingual-e5)
- [x] RQ3 runs (fast mode): English vs Hindi labels (native-speaker check of `configs/labels.yaml` still open)
- [x] Seeds 42, 3, 4 (distinct last-demo labels); paired bootstrap tests in `results/paired_p3.csv`
- [ ] Standard-mode check of key fast-mode results on an L4

**Output:** main results table.

## Phase 4 — Ablations (week 4) — RQ4

- [ ] Label correctness: gold vs random vs pseudo-labels
- [ ] Instruction language: English vs Hindi

## Phase 5 — Baselines (week 5) — RQ5

- [ ] Majority class (already logged in every run as `majority_f1`)
- [ ] XLM-R fine-tuned on English or Hindi, zero-shot transfer to dialects
- [ ] Translate-test with NLLB-200 distilled 600M
- [ ] LoRA on each small model with the 701 training sentences

**Gate:** if XLM-R beats every ICL method, report it plainly; it is a finding, not a failure.

## Phase 6 — Analysis (week 6)

- [ ] Heatmap model × language × strategy
- [ ] Bootstrap CIs (already in `runs.csv`); paired tests for key comparisons
- [ ] Correlate F1 with fertility and with relatedness to Hindi
- [ ] Confusion matrices

## Phase 7 — Demo app (weeks 6–7)

- [ ] Gradio app: input sentence, model and strategy, retrieved demos, label-probability bars
- [ ] Results dashboard tab; host on Hugging Face Spaces

## Phase 8 — Write-up (weeks 7–8)

- [ ] Report: introduction, related work, method, experiments, results, limitations
- [ ] Optional: DSPy prompt optimisation
- [ ] Clean README, release code and results

## Risks

| Risk | Fallback |
|---|---|
| A target language is missing from SIB-200 | Drop it; four languages are enough |
| Phase 3 run count too large for free GPUs | Cut to 3 models and 4 languages; keep all baselines |
| Gated models (Llama, Gemma) not approved in time | Use Qwen2.5, Sarvam-1 and BLOOM first |
| Hindi labels wrong or unnatural | Native-speaker review before RQ3 runs |
