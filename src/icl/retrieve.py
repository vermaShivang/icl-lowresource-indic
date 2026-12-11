"""Sentence embeddings for retrieved demos (multilingual-e5, mean pooling).

Embeddings are cached in memory and on disk (.cache/emb/) per (model, lang, split),
so each language is embedded once per Colab session.
"""

from pathlib import Path

import numpy as np

E5 = "intfloat/multilingual-e5-base"


class Retriever:
    def __init__(self, model=E5, dev=None, cache=".cache/emb", bs=64):
        import torch
        from transformers import AutoModel, AutoTokenizer
        self.torch, self.name, self.bs = torch, model, bs
        self.dev = dev or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tok = AutoTokenizer.from_pretrained(model)
        self.mdl = AutoModel.from_pretrained(model).to(self.dev).eval()
        self.dir, self.mem = Path(cache), {}

    def embed(self, texts):
        """L2-normalised mean-pooled embeddings; e5 expects a 'query: ' prefix."""
        t, out = self.torch, []
        with t.no_grad():
            for b in range(0, len(texts), self.bs):
                x = self.tok(["query: " + s for s in texts[b:b + self.bs]], padding=True,
                             truncation=True, max_length=256, return_tensors="pt").to(self.dev)
                h = self.mdl(**x).last_hidden_state
                m = x["attention_mask"].unsqueeze(-1).to(h.dtype)
                v = (h * m).sum(1) / m.sum(1)
                out.append(t.nn.functional.normalize(v, dim=-1).float().cpu().numpy())
        return np.concatenate(out)

    def get(self, lang, split, rows):
        key = (lang, split)
        if key not in self.mem:
            f = self.dir / f"{self.name.split('/')[-1]}__{lang}__{split}.npz"
            ids = np.array([r["index_id"] for r in rows])
            if f.exists():
                z = np.load(f)
                if np.array_equal(z["ids"], ids):
                    self.mem[key] = z["emb"]
            if key not in self.mem:
                e = self.embed([r["text"] for r in rows])
                f.parent.mkdir(parents=True, exist_ok=True)
                np.savez(f, ids=ids, emb=e)
                self.mem[key] = e
        return self.mem[key]
