"""Paired bootstrap of macro-F1 differences between settings, on the same test items.

Each setting's F1 is averaged over its seeds; items are resampled jointly, so the
interval reflects test-set noise for a paired comparison. '*' = 95% CI excludes 0.

    python scripts/paired.py --out results/paired_p1.csv
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from icl.metrics import macro_f1

# (name, (phase_a, k_a), (phase_b, k_b)) -> F1(a) - F1(b)
COMPS = [
    ("2-shot vs 0-shot, no calibration", ("p1_replication", 2), ("p1_replication", 0)),
    ("2-shot vs 0-shot, calibrated", ("p1_calib", 2), ("p1_calib", 0)),
    ("calibration effect, 2-shot", ("p1_calib", 2), ("p1_replication", 2)),
    ("calibration effect, 0-shot", ("p1_calib", 0), ("p1_replication", 0)),
]


def preds(d, phase, model, lang, k):
    fs = sorted(Path(d).glob(f"{phase}__{model}__{lang}__k{k}__random__s*.csv"))
    return [pd.read_csv(f) for f in fs]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="results/runs.csv")
    ap.add_argument("--preds", default="results/preds")
    ap.add_argument("--model", default="bloom-560m")
    ap.add_argument("--b", type=int, default=1000)
    ap.add_argument("--out")
    a = ap.parse_args()

    r = pd.read_csv(a.runs)
    langs = list(dict.fromkeys(r["lang"]))
    labs = sorted(pd.read_csv(next(Path(a.preds).glob("*.csv")))["gold"].unique())
    rng, rows = np.random.default_rng(0), []

    for l in langs:
        ps = {(ph, k): preds(a.preds, ph, a.model, l, k) for _, x, y in COMPS for ph, k in (x, y)}
        if any(not v for v in ps.values()):
            print("skip", l, "(missing predictions)")
            continue
        ref = next(iter(ps.values()))[0]
        ids, gold = ref["index_id"].values, ref["gold"].values
        for v in ps.values():
            assert all((x["index_id"].values == ids).all() for x in v), "items not aligned"
        pr = {key: [x["pred"].values for x in v] for key, v in ps.items()}
        f = lambda key, i: np.mean([macro_f1(gold[i], p[i], labs) for p in pr[key]])
        full = np.arange(len(gold))
        bs = [rng.integers(0, len(gold), len(gold)) for _ in range(a.b)]
        for name, x, y in COMPS:
            d = f(x, full) - f(y, full)
            lo, hi = np.quantile([f(x, i) - f(y, i) for i in bs], [0.025, 0.975])
            rows.append(dict(lang=l, comparison=name, delta=round(d, 4), lo=round(lo, 4),
                             hi=round(hi, 4), sig="*" if lo > 0 or hi < 0 else ""))

    t = pd.DataFrame(rows)
    pd.set_option("display.width", 160)
    print(t.pivot(index="lang", columns="comparison", values="delta").reindex(langs).round(3).to_string())
    print("\nfull table with 95% CIs:\n" + t.to_string(index=False))
    if a.out:
        t.to_csv(a.out, index=False)
        print("saved", a.out)


if __name__ == "__main__":
    main()
