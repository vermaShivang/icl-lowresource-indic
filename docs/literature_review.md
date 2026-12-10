# Literature review (summary)

Few-shot ICL on low-resource languages works best with large models; small models often lose accuracy when given demonstrations. Most entries below were read from abstracts; Toukmaji & Flanigan (2025) and Pokharel et al. (2025) were read in full. "n/r" = model size not retrieved.

## Low-resource languages, 2021–2026

| Paper | Languages | Model size | Method | Finding |
|---|---|---|---|---|
| [Li, Zhao & Scarton, EMNLP 2025](https://arxiv.org/abs/2508.19089) | 20 under-represented, 5 extremely low-resource | 3 multilingual LLMs (n/r) | Zero-shot ICL + alignment, few-shot ICL, PEFT | Zero-shot ICL with alignment best for extremely low-resource; avoid fine-tuning on unseen scripts |
| [Toukmaji & Flanigan, 2025](https://arxiv.org/abs/2506.19187) | Hausa, Kinyarwanda, Luganda, Burmese, Thai | Llama 2 7B, MPT-7B, Phi-2 | Prompting, translate-test, LAFT, FOCUS, instruction tuning | Prompting and translate-test beat gradient methods; drop traced to catastrophic forgetting |
| [Tu, Xue & Shi, 2025](https://arxiv.org/abs/2502.11364) | LRL tasks, HRL demos | n/r | Mixed high-resource demos vs English-only | Mixed HRL demos beat English-only, most for LRL tasks |
| [Razumovskaia et al., 2024](https://arxiv.org/abs/2403.01929) | 6 languages incl. Amharic | n/r | ICL vs SFT vs instruction tuning | Instruction tuning has the best performance-to-cost trade-off; ICL weak for LRLs |
| [Cahyawijaya et al., 2024](https://arxiv.org/abs/2403.16512) | 25 low-, 7 higher-resource | n/r | Cross-lingual ICL with alignment | Query alignment beats label alignment; HRL labels often best |
| [Court & Elsner, 2024](https://arxiv.org/abs/2406.15625) | Quechua → Spanish | Small LLMs (n/r) | Dictionary/grammar context in prompt | Small LLMs translate zero-shot with minimal relevant context |
| [Tejaswi et al., 2024](https://arxiv.org/abs/2406.14670) | Several incl. Tamil | n/r | Vocabulary extension + continued pretraining | ~10K added tokens close the efficiency gap |
| [Sarvam-1, 2024](https://www.sarvam.ai/blogs/sarvam-1) | 10 Indian languages + English | 2B | Pretraining on ~2T Indic tokens | Vendor report: 4–6x faster inference, fertility 1.4–2.1 |
| [Aya, ACL 2024](https://arxiv.org/abs/2402.07827) | 101 languages | 13B | Instruction fine-tuning | Beats mT0 and BLOOMZ with twice the coverage |
| [NLLB, 2022](https://arxiv.org/abs/2207.04672) | 200 languages | 600M–54.5B | Massively multilingual MT | +44% over previous state of the art |
| [Shi et al., MGSM, 2023](https://arxiv.org/abs/2210.03057) | 10 languages | GPT-3, PaLM-540B | Multilingual CoT | CoT emerges with scale, holds in underrepresented languages |
| [Lin et al., XGLM, 2022](https://arxiv.org/abs/2112.10668) | 30 languages | up to 7.5B | Few-shot cross-lingual prompting | Beats similar-size GPT-3 on multilingual reasoning |

## Small models, 2021–2026

| Paper | Languages | Model size | Method | Finding |
|---|---|---|---|---|
| [Pokharel et al., AAAI 2025](https://arxiv.org/abs/2501.05629) | 204 languages | 560M–7.5B | 0- vs 2-shot ICL | Small models do better zero-shot on unseen/low-resource languages |
| [Ponce & Etchegoyhen, 2025](https://arxiv.org/abs/2503.01611) | en, fr, es, eu | <2B to 8B | ICL vs instruction tuning vs DPO | Small multilingual models follow instructions worse under ICL |
| [Lu et al., 2024](https://arxiv.org/abs/2409.15790) | English | 100M–5B | ICL benchmark | 5-shot +2.1% on average; some small models get worse |
| [Wei et al., 2023](https://arxiv.org/abs/2303.03846) | English | various | Flipped/unrelated labels | Small models ignore flipped labels, rely on priors |

## Before 2021

| Paper | Finding |
|---|---|
| [Brown et al., GPT-3, 2020](https://arxiv.org/abs/2005.14165) | Few-shot ability grows faster with scale than zero-shot |
| [Conneau et al., XLM-R, 2020](https://arxiv.org/abs/1911.02116) | +15.7 XNLI on Swahili, +11.4 on Urdu; curse of multilinguality |
| [Wu & Dredze, 2020](https://arxiv.org/abs/2005.09093) | mBERT much worse on low-resource languages |
| [Joshi et al., 2020](https://arxiv.org/abs/2004.09095) | Six resource classes of the world's languages |
| [Koehn & Knowles, 2017](https://arxiv.org/abs/1706.03872) | NMT worse than SMT with little data |
