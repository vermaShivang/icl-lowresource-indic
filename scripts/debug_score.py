"""Print label scores for a few test sentences under different dtypes.

    python scripts/debug_score.py
    python scripts/debug_score.py --model bigscience/bloom-560m --lang eng_Latn --n 3
"""

import argparse

import numpy as np

from icl.data import labels, load
from icl.prompts import build, sample
from icl.scoring import load_model, score


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="bigscience/bloom-560m")
    ap.add_argument("--lang", default="eng_Latn")
    ap.add_argument("--n", type=int, default=3)
    ap.add_argument("--dtypes", nargs="+", default=["float16", "float32"])
    a = ap.parse_args()

    d = load(a.lang)
    labs = labels(d["train"])
    verb = {y: y for y in labs}
    print("labels:", labs)
    print("gold of first 20 test items:", [r["category"] for r in d["test"][:20]])

    for dt in a.dtypes:
        tok, mdl, dev = load_model(a.model, dtype=dt)
        print(f"\n=== {a.model} dtype={dt} device={dev} ===")
        for r in sample(d["test"], a.n, seed=0):
            pr = build(r["text"], [], verb, 0)
            try:
                s = score(tok, mdl, dev, pr, labs)
                print(f"gold={r['category']:20s} pred={labs[int(np.argmax(s))]:20s}",
                      " ".join(f"{y[:5]}={v:.2f}" for y, v in zip(labs, s)))
            except FloatingPointError as e:
                print("NaN/inf:", e)
        del mdl


if __name__ == "__main__":
    main()
