"""Phase 0: check which target/reference languages SIB-200 provides.

    python scripts/check_coverage.py
"""

import argparse
import csv
from pathlib import Path

import yaml

from icl.data import coverage, load


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--langs", default="configs/langs.yaml")
    ap.add_argument("--out", default="results/coverage.csv")
    a = ap.parse_args()

    cfg = yaml.safe_load(open(a.langs, encoding="utf-8"))
    langs = cfg["reference"] + cfg["target"]
    cov = coverage(langs)
    rows = []
    for l in langs:
        n = {s: len(v) for s, v in load(l).items()} if cov[l] else {}
        rows.append(dict(lang=l, name=cfg["names"].get(l, ""), in_sib200=cov[l],
                         train=n.get("train", 0), dev=n.get("validation", 0), test=n.get("test", 0)))
        print(f"{l:10s} {rows[-1]['name']:14s} {'yes' if cov[l] else 'MISSING':8s} {n}")

    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print("saved", a.out)


if __name__ == "__main__":
    main()
