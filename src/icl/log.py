"""Append one row per run to results/runs.csv and save per-item predictions."""

import csv
import subprocess
from datetime import datetime, timezone
from pathlib import Path

COLS = ["ts", "run_id", "phase", "model", "lang", "k", "strategy", "demo_lang", "label_lang",
        "norm", "calib", "seed", "n", "f1", "f1_lo", "f1_hi", "acc", "majority_f1", "top_pred", "top_share",
        "avg_tok", "over_ctx", "git_sha"]


def sha():
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"],
                                       stderr=subprocess.DEVNULL, text=True).strip()
    except Exception:
        return ""


def run_id(phase, model, lang, k, strategy, seed):
    m = model.split("/")[-1]
    return f"{phase}__{m}__{lang}__k{k}__{strategy}__s{seed}"


def append(row, path="results/runs.csv"):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    new = not p.exists()
    row = {"ts": datetime.now(timezone.utc).isoformat(timespec="seconds"), "git_sha": sha(), **row}
    with p.open("a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=COLS, extrasaction="ignore")
        if new:
            w.writeheader()
        w.writerow(row)


def save_preds(rid, ids, gold, pred, scores, d="results/preds"):
    p = Path(d)
    p.mkdir(parents=True, exist_ok=True)
    with (p / f"{rid}.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["index_id", "gold", "pred", "scores"])
        for i, g, y, s in zip(ids, gold, pred, scores):
            w.writerow([i, g, y, ";".join(f"{v:.4f}" for v in s)])
