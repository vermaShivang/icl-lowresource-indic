"""Log-likelihood label scoring for causal LMs.

Logits are computed only at label positions, because a full logits tensor over a
large vocabulary (250k for BLOOM, 256k for Gemma) does not fit in GPU memory for
long few-shot prompts. Final logit soft-capping (Gemma 2) is applied when the
model config defines it.

Default dtype is float32 for safety. score() raises on NaN/inf, because NaN scores
would silently make every prediction the first label (np.argmax of an all-NaN row is 0).
"""

import torch

DTYPES = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}


def _from_pretrained(cls, name, dt):
    import transformers
    major, minor = (int(x) for x in transformers.__version__.split(".")[:2])
    kw = {"dtype": dt} if (major, minor) >= (4, 56) else {"torch_dtype": dt}
    return cls.from_pretrained(name, **kw)


def load_model(name, dev=None, dtype="float32"):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    dev = dev or ("cuda" if torch.cuda.is_available() else "cpu")
    dt = DTYPES[dtype] if dev == "cuda" else torch.float32
    tok = AutoTokenizer.from_pretrained(name)
    mdl = _from_pretrained(AutoModelForCausalLM, name, dt).to(dev).eval()
    return tok, mdl, dev


def ctx_from_config(c):
    return (getattr(c, "max_position_embeddings", None) or getattr(c, "seq_length", None)
            or getattr(c, "n_positions", None) or 2048)


def ctx_len(mdl):
    return ctx_from_config(mdl.config)


@torch.no_grad()
def score(tok, mdl, dev, prompt, labels, norm="sum", bs=7):
    """Return one log-prob per label string (prefixed with a space)."""
    p = tok(prompt)["input_ids"]
    ls = [tok(" " + y, add_special_tokens=False)["input_ids"] for y in labels]
    head = mdl.get_output_embeddings()
    cap = getattr(mdl.config, "final_logit_softcapping", None)
    pad, s0, out = tok.pad_token_id or 0, len(p) - 1, []
    for b in range(0, len(ls), bs):
        chunk = ls[b:b + bs]
        seqs = [p + l for l in chunk]
        L = max(map(len, seqs))
        ids = torch.full((len(seqs), L), pad)
        att = torch.zeros_like(ids)
        for i, s in enumerate(seqs):
            ids[i, :len(s)] = torch.tensor(s)
            att[i, :len(s)] = 1
        h = mdl.base_model(input_ids=ids.to(dev), attention_mask=att.to(dev)).last_hidden_state
        for i, l in enumerate(chunk):
            z = head(h[i, s0:s0 + len(l)]).float()
            if cap:
                z = torch.tanh(z / cap) * cap
            lp = z.log_softmax(-1)[torch.arange(len(l)), torch.tensor(l, device=dev)]
            out.append((lp.mean() if norm == "mean" else lp.sum()).item())
    if not all(torch.isfinite(torch.tensor(out))):
        raise FloatingPointError(f"non-finite label scores {out}; use dtype: float32 in the config")
    return out
