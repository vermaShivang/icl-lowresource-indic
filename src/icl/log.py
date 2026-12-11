"""Append one row per run to results/runs.csv and save per-item predictions."""

import csv
import subprocess
from datetime import datetime, timezone
from pathlib import Path

COLS = ["ts", "run_id", "phase", "model", "lang", "k", "strategy", "demo_lang", "label_lang",
        "norm", "calib", "seed", "n", "f1", "f1_lo", "f1_hi", "acc", "majority_f1", "top_pred",
        "top_share", "avg_tok", "over_ctx", "secs", "git_sha"]


def sha():
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"],
                                       stderr=subprocess.DEVNULL, text=True).strip()
    except Exception:
        return ""


def run_id(phase, model, lang, k, strategy, seed, label_lang=None, calib=None):
    """Phase 1 ids omit label_lang/calib (the phase name carried calib); Phase 3 ids include them."""
    m = model.split("/")[-1]
    mid = f"__{label_lang}__{calib}" if label_lang is not None else ""
    return f"{phase}__{m}__{lang}__k{k}__{strategy}{mid}__s{seed}"


def done(path="results/runs.csv"):
    """{(run_id, n)} already logged, so interrupted Colab runs can resume."""
    p = Path(path)
    if not p.exists():
        return set()
    with p.open(encoding="utf-8") as f:
        return {(r["run_id"], int(r["n"])) for r in csv.DictReader(f) if r.get("n")}


def _migrate(p):
    """Rewrite an existing CSV whose header differs from COLS (new columns left blank)."""
    with p.open(encoding="utf-8") as f:
        rd = csv.DictReader(f)
        if rd.fieldnames == COLS:
            return
        rows = list(rd)
    extra = [c for c in (rd.fieldnames or []) if c not in COLS]
    with p.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=COLS + extra)
        w.writeheader()
        w.writerows(rows)


def append(row, path="results/runs.csv"):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    if p.exists():
        _migrate(p)
    else:
        with p.open("w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(COLS)
    with p.open(encoding="utf-8") as f:
        cols = next(csv.reader(f))
    row = {"ts": datetime.now(timezone.utc).isoformat(timespec="seconds"), "git_sha": sha(), **row}
    with p.open("a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writerow(row)


def save_preds(rid, ids, gold, pred, scores, d="results/preds"):
    p = Path(d)
    p.mkdir(parents=True, exist_ok=True)
    with (p / f"{rid}.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["index_id", "gold", "pred", "scores"])
        for i, g, y, s in zip(ids, gold, pred, scores):
            w.writerow([i, g, y, ";".join(f"{v:.4f}" for v in s)])
