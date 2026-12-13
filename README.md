# Small-Model In-Context Learning for Low-Resource Indic Languages

Does few-shot in-context learning (ICL) help or hurt **small language models (≤3B parameters)** on **low-resource Indic languages**? This project tests demo selection, label language and transfer from Hindi on five Hindi-related languages, and compares training-free ICL with fine-tuned and translation baselines.

| | |
|---|---|
| **Task** | Topic classification, [SIB-200](https://aclanthology.org/2024.eacl-long.14) (7 labels, 701 train / 99 dev / 204 test per language, parallel across 205 languages) |
| **Target languages** | Bhojpuri (`bho_Deva`), Maithili (`mai_Deva`), Magahi (`mag_Deva`), Awadhi (`awa_Deva`), Chhattisgarhi (`hne_Deva`) |
| **Reference languages** | Hindi (`hin_Deva`), English (`eng_Latn`) |
| **Models** | BLOOM-560M (replication), Qwen2.5 1.5B/3B, Llama 3.2 1B/3B, Gemma 2 2B, Sarvam-1 2B |
| **Scoring** | Log-likelihood of each candidate label; metric = macro F1 |
| **Base paper** | [Pokharel et al., AAAI 2025](https://arxiv.org/abs/2501.05629) |

## Research questions

| # | Question | Builds on |
|---|---|---|
| RQ1 | Does few-shot beat zero-shot for small models on these languages? | Pokharel et al. 2025 |
| RQ2 | Which demos work best: random, retrieved, Hindi, or mixed high-resource? | Cahyawijaya et al. 2024; Tu et al. 2025 |
| RQ3 | Should labels be in English, Hindi or the target language? | Cahyawijaya et al. 2024 |
| RQ4 | How much do correct labels matter for small models? | Min et al. 2022; Wei et al. 2023 |
| RQ5 | How does the best ICL setup compare with LoRA, translate-test and fine-tuned XLM-R? | Toukmaji & Flanigan 2025; Razumovskaia et al. 2024; Adelani et al. 2024 |

## Project status

| Phase | Work | Status |
|---|---|---|
| 0 | Setup and scoping: languages, models, seen/unseen table, logging | Mostly done — all 7 languages present in SIB-200; seen/unseen table still unverified |
| 1 | Replicate Pokharel et al. (BLOOM-560M, 0 vs 2 shots per class), with and without calibration | **Done** — few-shot hurts in all 7 languages; calibration helps but calibrated 0-shot stays best (see `docs/experiment_log.md`) |
| 2 | Tokenizer fertility and demo fit per model and language | Done (`results/fertility.csv`) |
| 3 | Core ICL experiments (RQ1–RQ3): shots, demo source (Hindi/English/mixed/retrieved), label language | Fast mode **done** (4 models, 3 seeds, paired tests in `results/paired_p3.csv`); standard-mode check pending |
| 4 | Ablations: label correctness, prompt language (RQ4) | Not started |
| 5 | Baselines: majority, XLM-R, translate-test, LoRA (RQ5) | Not started |
| 6 | Analysis: heatmaps, bootstrap CIs, error analysis | Not started |
| 7 | Demo app (Gradio, Hugging Face Spaces) | Not started |
| 8 | Write-up | Not started |

Full plan with gates: [docs/project_plan.md](docs/project_plan.md).

## Repository layout

```
configs/            experiment configs (YAML)
docs/               plan, literature review, baselines, seen/unseen table, experiment log
notebooks/          Colab notebooks (01 = self-contained replication)
results/            one CSV row per run (schema in results/README.md)
scripts/            entry points: check_coverage, fertility, run_icl
src/icl/            library: data, prompts, scoring, metrics, logging
tests/              unit tests for parts that need no GPU or network
```

## Quick start (Colab, GPU runtime)

```bash
git clone https://github.com/vermaShivang/icl-lowresource-indic.git   # private: use a token
cd icl-lowresource-indic
pip install -r requirements.txt
pip install -e .

python scripts/check_coverage.py                       # Phase 0: which languages SIB-200 has
python scripts/fertility.py --config configs/models.yaml   # Phase 2
python scripts/run_icl.py --config configs/replication.yaml --n-test 20   # Phase 1 smoke test
python scripts/run_icl.py --config configs/replication.yaml               # Phase 1 full run
python scripts/run_icl.py --config configs/rq1_shots.yaml --models Qwen/Qwen2.5-1.5B   # Phase 3 (resumable)
```

Results append to `results/runs.csv`; `python scripts/summarize.py --min-n 204` prints the language × (calibration, k) table and `python scripts/paired.py` gives paired bootstrap CIs for the key differences.

**Notebooks**
- `notebooks/02_phase1_presentation.ipynb`: presentation-ready Phase 1 walkthrough (data, method, live example, results, charts). Set `MODE` to `load`, `quick` or `full`.
- `notebooks/01_replication_pokharel.ipynb`: standalone Phase 1 replication without cloning the repo.
- `notebooks/03_phase2_3_runs.ipynb`: runs Phase 2 and Phase 3 on Colab, pushing results after each model.
- `notebooks/04_phase3_fast.ipynb`: Phase 3 in fast mode (see below).
- `notebooks/05_phase3_presentation.ipynb`: presentation-ready Phase 3 walkthrough (design, method, RQ1–RQ3 figures, significance table, findings). Reads saved results only; optional live demo runs in a temporary copy. Figures in `results/figures/`.

## Two ways to run Phase 3

| | Standard | Fast |
|---|---|---|
| Script | `scripts/run_icl.py` | `scripts/run_icl_fast.py` |
| Demo order | Reshuffled per test sentence | Fixed per seed |
| Demo prefix | Scored 7× per sentence | Computed once per run (KV cache) |
| Calibration | Extra pass per sentence | Once per run |
| Results phase | `p3` | `p3_fast` |
| Use for | Final results (planned on an L4 GPU) | Presentation and quick iteration |

Both read the same configs. The fast script imports the standard script's run planning and adds new files only; `run_icl.py` and `src/icl/scoring.py` are unchanged. Each fast run of a new (model, k) first checks fast against full scoring on 2 sentences and stops on a mismatch.

The code before fast mode was added is tagged `phase3-full-v1-complete-execution-without-any-changes` (commit `c025ae7`).

Fast-mode runs can also be scored with **batch calibration** after the fact (`scripts/batch_calib.py`, no model runs): each label's mean score over a run's test inputs is subtracted before the argmax, which removes any bias that is constant within a fixed prompt. The fast-mode code before this was added is tagged `phase3-fast-v1-before-batch-calibration` (commit `b5618dd`).

## Tests

```bash
pytest -q
```

Tests cover demo selection, prompt building and metrics. They need no GPU, model download or network.

## Key references

- Pokharel et al. (2025). [The Impact of Model Scaling on Seen and Unseen Language Performance](https://arxiv.org/abs/2501.05629). AAAI.
- Adelani et al. (2024). [SIB-200](https://aclanthology.org/2024.eacl-long.14). EACL.
- Cahyawijaya, Lovenia & Fung (2024). [LLMs Are Few-Shot In-Context Low-Resource Language Learners](https://arxiv.org/abs/2403.16512).
- Tu, Xue & Shi (2025). [Blessing of Multilinguality](https://arxiv.org/abs/2502.11364).
- Toukmaji & Flanigan (2025). [Prompt, Translate, Fine-Tune, Re-Initialize, or Instruction-Tune?](https://arxiv.org/abs/2506.19187)
- Razumovskaia, Vulić & Korhonen (2024). [Analyzing and Adapting LLMs for Few-Shot Multilingual NLU](https://arxiv.org/abs/2403.01929).
- Wei et al. (2023). [Larger language models do in-context learning differently](https://arxiv.org/abs/2303.03846).
- Min et al. (2022). [Rethinking the Role of Demonstrations](https://arxiv.org/abs/2202.12837). EMNLP.

Full review: [docs/literature_review.md](docs/literature_review.md).

## Author

Shivang Verma, B.Tech CSE, Graphic Era (Deemed to be University), Dehradun.

## License

MIT — see [LICENSE](LICENSE). SIB-200 and each model have their own licenses; check them before redistribution.
