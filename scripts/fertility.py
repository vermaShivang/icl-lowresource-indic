"""Phase 2: tokenizer fertility and how many demos fit, per model x language.

Downloads tokenizers and model configs only (no weights, no GPU needed).

    python scripts/fertility.py
    python scripts/fertility.py --only Qwen/Qwen2.5-1.5B sarvamai/sarvam-1

Columns: tok_per_word, char_per_tok (on the test sentences); demo_tok = mean tokens of
one formatted demo ("Text: ...\\nTopic: <label>\\n\\n", train sentences); prompt_k1/k2/k4 =
estimated prompt tokens with 1/2/4 demos per class; ctx = context length; max_k = most
demos per class that fit (mean-length estimate, 16-token margin).
"""

import argparse
import csv
from pathlib import Path

import numpy as np
import yaml
from transformers import AutoConfig, AutoTokenizer

from icl.data import coverage, labels, load
from icl.fertility import fertility
from icl.prompts import fmt, head
from icl.scoring import ctx_from_config


def ntok(tok, s):
    return len(tok(s, add_special_tokens=False)["input_ids"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="configs/models.yaml")
    ap.add_argument("--langs", default="configs/langs.yaml")
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--out", default="results/fertility.csv")
    a = ap.parse_args()

    ms = [m["id"] for m in yaml.safe_load(open(a.models))["models"]]
    if a.only:
        ms = [m for m in ms if m in a.only]
    lc = yaml.safe_load(open(a.langs, encoding="utf-8"))
    langs = [l for l, ok in coverage(lc["reference"] + lc["target"]).items() if ok]
    labs = labels(load(langs[0])["train"])
    verb = {y: y for y in labs}

    rows = []
    for m in ms:
        try:
            tok = AutoTokenizer.from_pretrained(m)
            ctx = ctx_from_config(AutoConfig.from_pretrained(m))
        except Exception as e:
            print(f"skip {m}: {type(e).__name__} (gated? run huggingface-cli login)")
            continue
        h = ntok(tok, head(verb))
        for l in langs:
            te, tr = load(l)["test"], load(l)["train"]
            d = float(np.mean([ntok(tok, fmt(r["text"], r["category"])) for r in tr]))
            q = float(np.mean([ntok(tok, fmt(r["text"])) for r in te]))
            est = lambda k: h + k * len(labs) * d + q
            r = dict(model=m, lang=l, **fertility(tok, [x["text"] for x in te]),
                     demo_tok=round(d, 1), prompt_k1=int(est(1)), prompt_k2=int(est(2)),
                     prompt_k4=int(est(4)), ctx=ctx,
                     max_k=int((ctx - 16 - h - q) // (len(labs) * d)))
            r["tok_per_word"], r["char_per_tok"] = round(r["tok_per_word"], 3), round(r["char_per_tok"], 3)
            rows.append(r)
            print(f"{m:28s} {l:10s} tok/word={r['tok_per_word']:.2f} demo={d:5.1f} "
                  f"k4~{r['prompt_k4']:5d} ctx={ctx} max_k={r['max_k']}")

    if rows:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        with open(a.out, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        print("saved", a.out)


if __name__ == "__main__":
    main()
