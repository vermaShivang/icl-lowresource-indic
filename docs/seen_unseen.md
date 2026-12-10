# Seen vs unseen languages per model (Phase 0)

Pokharel et al. (2025) found that "seen" (in pretraining) vs "unseen" languages behave very differently under ICL, so every result needs this label.

**Status: unverified draft.** Entries below come from memory of the model papers and cards, not from a check against them. Replace each `?` and confirm each entry with a link before using it in the report.

| Model | Hindi | Bhojpuri | Maithili | Magahi | Awadhi | Chhattisgarhi | Source to check |
|---|---|---|---|---|---|---|---|
| BLOOM-560M / BLOOMZ-560M | seen | unseen? | unseen? | unseen? | unseen? | unseen? | BLOOM paper, ROOTS language list |
| XGLM-564M | seen | unseen? | unseen? | unseen? | unseen? | unseen? | XGLM paper, 30-language list |
| Qwen2.5 1.5B / 3B | ? | ? | ? | ? | ? | ? | Qwen2.5 technical report |
| Llama 3.2 1B / 3B | supported (official) | ? | ? | ? | ? | ? | Llama 3.2 model card |
| Gemma 2 2B | ? | ? | ? | ? | ? | ? | Gemma 2 report |
| Sarvam-1 2B | seen | ? | ? | ? | ? | ? | Sarvam-1 blog (10 Indic languages + English) |

"unseen" here means the language is not listed in the pretraining data. Web-crawled data can still contain some text in it, so treat "unseen" as "not deliberately included".
