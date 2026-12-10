"""Tokenizer fertility: tokens per whitespace word, and characters per token."""


def fertility(tok, texts):
    words = sum(len(t.split()) for t in texts)
    chars = sum(len(t) for t in texts)
    toks = sum(len(tok(t, add_special_tokens=False)["input_ids"]) for t in texts)
    return dict(tok_per_word=toks / max(words, 1), char_per_tok=chars / max(toks, 1),
                tokens=toks, words=words)
