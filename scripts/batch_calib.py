"""Batch-calibrated results from saved predictions (no model runs).

Reads runs from --runs, applies batch calibration to each run's saved label scores
(results/preds/<run_id>.csv) and writes rows in the runs.csv format, with
calib = "bc" (from uncalibrated runs) or "cf+bc" (from N/A-calibrated runs).
The output works with scripts/summarize.py.

    python scripts/batch_calib.py --where phase=p3_fast --out results/batch_calib.csv
    python scripts/summarize.py --runs results/batch_calib.csv --where calib=bc --where seed=42,3,4 --rows model lang --cols k
"""

import argparse
from collections import Counter
from pathlib import Path

import pandas as pd

from icl import metrics
from icl.calib import batch_calibrate, parse_scores


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="results/runs.csv")
    ap.add_argument("--preds", default="results/preds")
    ap.add_argument("--where", action="append", default=[], help="key=v1,v2 filter on --runs")
    ap.add_argument("--out", default="results/batch_calib.csv")
    a = ap.parse_args()

    r = pd.read_csv(a.runs)
    r["calib"] = r["calib"].fillna("none") if "calib" in r else "none"
    for w in a.where:
        key, vals = w.split("=", 1)
        r = r[r[key].astype(str).isin(vals.split(","))]
    r = r.drop_duplicates("run_id", keep="last")

    rows, skipped = [], Counter()
    for _, x in r.iterrows():
        f = Path(a.preds) / f"{x['run_id']}.csv"
        if not f.exists():
            skipped["no preds file"] += 1
            continue
        p = pd.read_csv(f)
        if len(p) != int(x["n"]):                # preds file overwritten by a run with another n
            skipped["n mismatch"] += 1
            continue
        labs = sorted(p["gold"].unique()) if p["gold"].nunique() == 7 else None
        if labs is None:
            skipped["fewer than 7 gold labels"] += 1
            continue
        s = batch_calibrate(parse_scores(p["scores"]))
        pred = [labs[i] for i in s.argmax(1)]
        gold = p["gold"].tolist()
        f1 = metrics.macro_f1(gold, pred, labs)
        lo, hi = metrics.boot_ci(gold, pred, labs)
        top, cnt = Counter(pred).most_common(1)[0]
        row = x.to_dict()
        row.update(calib="bc" if x["calib"] == "none" else f"{x['calib']}+bc", f1=round(f1, 4),
                   f1_lo=round(lo, 4), f1_hi=round(hi, 4), acc=round(metrics.acc(gold, pred), 4),
                   top_pred=top, top_share=round(cnt / len(pred), 3),
                   run_id=x["run_id"] + "__bc")
        rows.append(row)

    out = pd.DataFrame(rows)
    out.to_csv(a.out, index=False)
    print(f"{len(out)} batch-calibrated runs -> {a.out}")
    for k, v in skipped.items():
        print(f"skipped {v} runs: {k}")


if __name__ == "__main__":
    main()
