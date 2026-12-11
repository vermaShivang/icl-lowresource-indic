import csv
import importlib.util
import sys
from pathlib import Path

import numpy as np

from icl.calib import batch_calibrate, parse_scores

LABS = ["a", "b", "c", "d", "e", "f", "g"]


def test_batch_calibration_removes_constant_bias():
    rng = np.random.default_rng(0)
    gold = np.repeat(np.arange(7), 10)
    s = rng.normal(size=(70, 7))
    s[np.arange(70), gold] += 3                   # informative signal
    biased = s + np.array([0, 0, 0, 0, 0, 8, 0])  # constant push to one label (e.g. recency)
    assert (biased.argmax(1) == 5).mean() > 0.9
    assert (batch_calibrate(biased).argmax(1) == gold).mean() > 0.9
    assert np.allclose(batch_calibrate(biased), batch_calibrate(s))   # constant shifts cancel exactly
    assert np.allclose(batch_calibrate(biased).mean(0), 0)


def test_parse_scores():
    assert parse_scores(["1.0;-2.5", "0;3"]).tolist() == [[1.0, -2.5], [0.0, 3.0]]


def test_batch_calib_script(tmp_path):
    root = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location("batch_calib", root / "scripts" / "batch_calib.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    preds = tmp_path / "preds"
    preds.mkdir()
    gold = [LABS[i % 7] for i in range(28)]
    rows = []
    for rid, calib, n in [("r_none", "none", 28), ("r_cf", "cf", 28), ("r_bad", "none", 204)]:
        with (preds / f"{rid}.csv").open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["index_id", "gold", "pred", "scores"])
            for i, g in enumerate(gold):
                sc = [0.0] * 7
                sc[LABS.index(g)] = 1.0
                sc[5] += 5.0                       # biased raw scores: always "f"
                w.writerow([i, g, "f", ";".join(map(str, sc))])
        rows.append(dict(run_id=rid, phase="p", model="m", lang="x", k=2, strategy="random",
                         label_lang="en", calib=calib, seed=42, n=n, f1=0.0))
    runs = tmp_path / "runs.csv"
    with runs.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    out = tmp_path / "bc.csv"
    sys.argv = ["batch_calib.py", "--runs", str(runs), "--preds", str(preds), "--out", str(out)]
    mod.main()
    got = {r["run_id"]: r for r in csv.DictReader(out.open())}
    assert set(got) == {"r_none__bc", "r_cf__bc"}          # n mismatch skipped
    assert got["r_none__bc"]["calib"] == "bc" and got["r_cf__bc"]["calib"] == "cf+bc"
    assert float(got["r_none__bc"]["f1"]) == 1.0
