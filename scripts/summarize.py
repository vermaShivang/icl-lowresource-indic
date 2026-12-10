"""Summarise results/runs.csv: mean macro F1 over seeds, per language x (calib, k).

    python scripts/summarize.py
    python scripts/summarize.py --model bloom-560m --min-n 204 --out results/summary_p1.csv
"""

import argparse

import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="results/runs.csv")
    ap.add_argument("--model")
    ap.add_argument("--min-n", type=int, default=0, help="drop smoke-test rows with fewer items")
    ap.add_argument("--out")
    a = ap.parse_args()

    r = pd.read_csv(a.runs)
    r["calib"] = r.get("calib", pd.Series(["none"] * len(r))).fillna("none")
    r = r[r["n"] >= a.min_n]
    if a.model:
        r = r[r["model"].str.contains(a.model)]
    order = list(dict.fromkeys(r["lang"]))

    g = (r.groupby(["model", "lang", "calib", "k"])["f1"]
         .agg(["mean", "std", "count"]).reset_index())
    t = g.pivot_table(index=["model", "lang"], columns=["calib", "k"], values="mean")
    for c in t.columns.levels[0]:
        ks = sorted(t[c].columns)
        if len(ks) > 1:
            t[(c, f"d{ks[-1]}-0")] = t[(c, ks[-1])] - t[(c, ks[0])]
    t = t.sort_index(axis=1).reindex(order, level="lang")

    pd.set_option("display.width", 160)
    print("mean macro F1 over seeds (columns: calib, k; d = k_max minus 0-shot)\n")
    print(t.round(3).to_string())
    sd = g[g["count"] > 1]
    if len(sd):
        print(f"\nseed std: median {sd['std'].median():.3f}, max {sd['std'].max():.3f}")
    if a.out:
        t.round(4).to_csv(a.out)
        print("saved", a.out)


if __name__ == "__main__":
    main()
