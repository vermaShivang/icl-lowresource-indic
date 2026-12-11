"""Summarise results/runs.csv: mean macro F1 over seeds as a pivot table.

    python scripts/summarize.py --min-n 204                                   # Phase 1 view
    python scripts/summarize.py --where phase=p3 --where strategy=random,none --cols calib k
    python scripts/summarize.py --where phase=p3 --where k=2 --cols strategy --delta
    python scripts/summarize.py --where phase=p3 --rows lang --cols model k --where calib=cf

--where key=v1,v2  keep rows whose column is one of the values (repeatable)
--rows / --cols    pivot index and columns (default: model lang / calib k)
--delta            show F1 minus the matching 0-shot F1 (same model, lang, label_lang, calib)
"""

import argparse

import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="results/runs.csv")
    ap.add_argument("--where", action="append", default=[])
    ap.add_argument("--rows", nargs="+", default=["model", "lang"])
    ap.add_argument("--cols", nargs="+", default=["calib", "k"])
    ap.add_argument("--min-n", type=int, default=0, help="drop smoke-test rows with fewer items")
    ap.add_argument("--delta", action="store_true")
    ap.add_argument("--out")
    a = ap.parse_args()

    r = pd.read_csv(a.runs)
    for c, d in [("calib", "none"), ("label_lang", "en"), ("strategy", "random")]:
        r[c] = r[c].fillna(d) if c in r else d
    r["model"] = r["model"].str.split("/").str[-1]
    r = r[r["n"] >= a.min_n]
    rz = r                                   # 0-shot baseline ignores k/strategy filters
    for w in a.where:
        key, vals = w.split("=", 1)
        keep = lambda d: d[d[key].astype(str).isin(vals.split(","))]
        r = keep(r)
        if key not in ("k", "strategy", "demo_lang"):
            rz = keep(rz)
    if r.empty:
        raise SystemExit("no rows left after filtering")
    order = list(dict.fromkeys(r["lang"]))

    keys = a.rows + [c for c in a.cols if c not in a.rows]
    g = r.groupby(keys)["f1"].agg(["mean", "std", "count"]).reset_index()
    val = "mean"
    if a.delta:
        base = ["model", "lang", "label_lang", "calib"]
        z = rz[rz["k"] == 0].groupby(base)["f1"].mean().rename("f0").reset_index()
        g2 = r.groupby(sorted(set(keys) | set(base)))["f1"].mean().reset_index().merge(z, on=base)
        g2["delta"] = g2["f1"] - g2["f0"]
        g = g2.groupby(keys)["delta"].mean().reset_index()
        if "k" in g.columns:
            g = g[g["k"] != 0]
        val = "delta"
    t = g.pivot_table(index=a.rows, columns=a.cols, values=val)
    if "lang" in a.rows:
        t = t.reindex(order, level="lang") if len(a.rows) > 1 else t.reindex(order)

    pd.set_option("display.width", 200)
    print(("F1 minus matching 0-shot" if a.delta else "mean macro F1") + " over seeds\n")
    print(t.round(3).to_string())
    if not a.delta and (g["count"] > 1).any():
        sd = g[g["count"] > 1]["std"]
        print(f"\nseed std: median {sd.median():.3f}, max {sd.max():.3f}")
    if a.out:
        t.round(4).to_csv(a.out)
        print("saved", a.out)


if __name__ == "__main__":
    main()
