"""Paired bootstrap tests for Phase 3 fast-mode results (p3_fast), from saved predictions.

For each comparison A vs B: macro F1 per language (averaged over seeds), test items resampled
jointly for A and B within each language. Reports the per-language difference and the mean
difference over languages, each with a 95% percentile CI. '*' = CI excludes 0.
Batch calibration ('bc', 'cf+bc') is recomputed from the saved scores.

Comparisons
  RQ1   k = 1/2/4 vs 0-shot, per model and calibration (none, cf, bc)
  CAL   batch calibration vs none, at k = 0 and 4
  RQ2   Hindi / English / mixed / retrieved demos vs same-language random demos (k = 2)
  RQ3   Hindi vs English label words (k = 0 and 2)

    python scripts/paired_p3.py --out results/paired_p3.csv
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from icl.calib import batch_calibrate, parse_scores

MODELS = ["bigscience/bloom-560m", "Qwen/Qwen2.5-1.5B", "sarvamai/sarvam-1", "Qwen/Qwen2.5-3B"]
RQ23 = ["Qwen/Qwen2.5-1.5B", "sarvamai/sarvam-1"]


def mf1(g, p, K):
    """Macro F1 over K classes (same as sklearn average='macro', labels=all, zero_division=0)."""
    tp = np.bincount(g[g == p], minlength=K)
    d = np.bincount(p, minlength=K) + np.bincount(g, minlength=K)
    return float(np.mean(np.where(d > 0, 2 * tp / np.maximum(d, 1), 0.0)))


def comparisons():
    out = []
    for m in MODELS:
        for c in ("none", "cf", "bc"):
            for k in (1, 2, 4):
                out.append(("RQ1", f"k={k} vs 0-shot", m, c, (c, "en", "random", k), (c, "en", "none", 0)))
        for k in (0, 4):
            st = "none" if k == 0 else "random"
            out.append(("CAL", f"bc vs none, k={k}", m, "bc", ("bc", "en", st, k), ("none", "en", st, k)))
    for m in RQ23:
        for c in ("cf", "cf+bc"):
            for s in ("hindi", "english", "mixed", "retrieved"):
                out.append(("RQ2", f"{s} vs random, k=2", m, c, (c, "en", s, 2), (c, "en", "random", 2)))
            for k in (0, 2):
                st = "none" if k == 0 else "random"
                out.append(("RQ3", f"hi vs en labels, k={k}", m, c, (c, "hi", st, k), (c, "en", st, k)))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="results/runs.csv")
    ap.add_argument("--preds", default="results/preds")
    ap.add_argument("--phase", default="p3_fast")
    ap.add_argument("--seeds", default="42,3,4")
    ap.add_argument("--b", type=int, default=1000)
    ap.add_argument("--out", default="results/paired_p3.csv")
    a = ap.parse_args()

    r = pd.read_csv(a.runs)
    r = r[(r["phase"] == a.phase) & r["seed"].astype(str).isin(a.seeds.split(","))]
    r = r.drop_duplicates("run_id", keep="last")
    cache, labs = {}, None

    def preds(m, key, lang):
        """List of prediction arrays (one per seed) for a setting, aligned to gold order."""
        nonlocal labs
        calib, ll, st, k = key
        base = calib.replace("+bc", "").replace("bc", "none") if "bc" in calib else calib
        rows = r[(r.model == m) & (r.calib == base) & (r.label_lang == ll) & (r.strategy == st) &
                 (r.k == k) & (r.lang == lang)]
        out = []
        for rid in rows["run_id"]:
            if rid not in cache:
                f = Path(a.preds) / f"{rid}.csv"
                if not f.exists():
                    continue
                p = pd.read_csv(f).sort_values("index_id")
                labs = labs or sorted(p["gold"].unique())
                s = parse_scores(p["scores"])
                cache[rid] = (p["index_id"].values, np.array([labs.index(g) for g in p["gold"]]), s)
            ids, g, s = cache[rid]
            s = batch_calibrate(s) if "bc" in calib else s
            out.append((ids, g, s.argmax(1)))
        return out

    rng, res = np.random.default_rng(0), []
    langs = list(dict.fromkeys(r["lang"]))
    for rq, name, m, cal, ka, kb in comparisons():
        per, D = [], []
        for lang in langs:
            A, B = preds(m, ka, lang), preds(m, kb, lang)
            if not A or not B or len({len(x[0]) for x in A + B}) != 1:
                continue
            ids, g = A[0][0], A[0][1]
            assert all((x[0] == ids).all() for x in A + B), "items not aligned"
            K = len(labs)
            f = lambda S, i: np.mean([mf1(g[i], x[2][i], K) for x in S])
            full = np.arange(len(g))
            idx = rng.integers(0, len(g), (a.b, len(g)))
            d = np.array([f(A, i) - f(B, i) for i in idx])
            per.append((lang, f(A, full) - f(B, full), len(A), len(B)))
            D.append(d)
        if not per:
            continue
        D = np.array(D)
        for (lang, pt, na, nb), d in zip(per, D):
            lo, hi = np.quantile(d, [0.025, 0.975])
            res.append(dict(rq=rq, comparison=name, model=m.split("/")[-1], calib=cal, lang=lang,
                            delta=round(pt, 4), lo=round(lo, 4), hi=round(hi, 4),
                            sig="*" if lo > 0 or hi < 0 else "", seeds_a=na, seeds_b=nb))
        mean = D.mean(0)
        lo, hi = np.quantile(mean, [0.025, 0.975])
        pt = float(np.mean([x[1] for x in per]))
        res.append(dict(rq=rq, comparison=name, model=m.split("/")[-1], calib=cal, lang=f"mean of {len(per)}",
                        delta=round(pt, 4), lo=round(lo, 4), hi=round(hi, 4),
                        sig="*" if lo > 0 or hi < 0 else "", seeds_a=per[0][2], seeds_b=per[0][3]))

    t = pd.DataFrame(res)
    t.to_csv(a.out, index=False)
    m = t[t["lang"].str.startswith("mean")].copy()
    m["n_sig_langs"] = [((t.rq == x.rq) & (t.comparison == x.comparison) & (t.model == x.model) &
                         (t.calib == x.calib) & ~t["lang"].str.startswith("mean") & (t.sig == "*")).sum()
                        for x in m.itertuples()]
    pd.set_option("display.width", 200)
    print(m.drop(columns=["lang"]).to_string(index=False))
    print(f"\n{len(t)} rows -> {a.out} (per-language rows included)")


if __name__ == "__main__":
    main()
