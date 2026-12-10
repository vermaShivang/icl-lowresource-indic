"""Phase 2: tokenizer fertility for every model x language (tokenizers only, no weights).

    python scripts/fertility.py
    python scripts/fertility.py --only Qwen/Qwen2.5-1.5B sarvamai/sarvam-1
"""

import argparse
import csv
from pathlib import Path

import yaml
from transformers import AutoTokenizer

from icl.data import coverage, load
from icl.fertility import fertility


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
    texts = {l: [r["text"] for r in load(l)["test"]] for l in langs}

    rows = []
    for m in ms:
        try:
            tok = AutoTokenizer.from_pretrained(m)
        except Exception as e:
            print(f"skip {m}: {type(e).__name__} (gated? run huggingface-cli login)")
            continue
        for l in langs:
            r = dict(model=m, lang=l, **fertility(tok, texts[l]))
            rows.append(r)
            print(f"{m:28s} {l:10s} tok/word={r['tok_per_word']:.2f}")

    if rows:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        with open(a.out, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        print("saved", a.out)


if __name__ == "__main__":
    main()
