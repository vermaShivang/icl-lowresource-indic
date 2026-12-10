# Baseline work

## Base paper — Pokharel et al. (AAAI 2025)

[The Impact of Model Scaling on Seen and Unseen Language Performance](https://arxiv.org/abs/2501.05629) tested XGLM (564M–7.5B) and BLOOM/BLOOMZ (560M–7.1B) on 204 languages with SIB-200 and Flores-200, zero-shot and 2-shot. Small models struggled with few-shot ICL and did better zero-shot, especially on unseen and low-resource languages.

| Pokharel et al. | This project adds |
|---|---|
| Older models (XGLM, BLOOM) | Current small models (Qwen2.5, Gemma 2, Llama 3.2, Sarvam-1) |
| k = 0 and 2, random demos | k = 0, 1, 2, 4 with retrieved, Hindi and mixed-language demos |
| English prompts over all 204 languages | Focus on Hindi-related Indic languages; label-language ablation |
| Gold labels only | Gold vs random vs pseudo-label ablation |
| No training comparison | LoRA, translate-test and XLM-R baselines |

## Dataset paper — SIB-200 (Adelani et al., EACL 2024)

[SIB-200](https://aclanthology.org/2024.eacl-long.14): 701 train, 99 dev, 204 test sentences per language, parallel across 205 languages. GPT-4 prompting scored below 70% on 132 of 205 languages, and XLM-R cross-lingual transfer beat LLM prompting for many languages. A fine-tuned XLM-R is therefore a required baseline.

## Method papers per research question

| RQ | Baseline paper | What to replicate or compare |
|---|---|---|
| Demo selection | [Cahyawijaya et al., 2024](https://arxiv.org/abs/2403.16512); [Tu et al., 2025](https://arxiv.org/abs/2502.11364) | Retrieved demos, query alignment, mixed high-resource demos |
| Label language | [Cahyawijaya et al., 2024](https://arxiv.org/abs/2403.16512) | High-resource vs target-language labels |
| Label correctness | Min et al., 2022; [Wei et al., 2023](https://arxiv.org/abs/2303.03846) | Gold vs random labels, small vs large models |
| Prompting vs training | [Toukmaji & Flanigan, 2025](https://arxiv.org/abs/2506.19187); [Razumovskaia et al., 2024](https://arxiv.org/abs/2403.01929) | Prompting, translate-test, LoRA; Valid Output Recall metric |

## Experimental baselines (rows in the results table)

1. Majority class (logged automatically as `majority_f1`)
2. Zero-shot, every model
3. Random 2-shot (Pokharel et al.'s setup)
4. XLM-R fine-tuned on English or Hindi, zero-shot transfer
5. Translate-test with NLLB-200 distilled 600M
6. LoRA on the same small model, 701 training sentences
