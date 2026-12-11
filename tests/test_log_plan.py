import csv
import importlib.util
from pathlib import Path

from icl import log

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("run_icl", ROOT / "scripts" / "run_icl.py")
run_icl = importlib.util.module_from_spec(spec)
spec.loader.exec_module(run_icl)


def test_run_id_phase1_unchanged_phase3_extended():
    assert log.run_id("p1_replication", "bigscience/bloom-560m", "hin_Deva", 2, "random", 42) == \
        "p1_replication__bloom-560m__hin_Deva__k2__random__s42"
    assert log.run_id("p3", "Qwen/Qwen2.5-1.5B", "bho_Deva", 2, "hindi", 1, "en", "cf") == \
        "p3__Qwen2.5-1.5B__bho_Deva__k2__hindi__en__cf__s1"


def test_append_migrates_old_header_and_done(tmp_path):
    p = tmp_path / "runs.csv"
    old = ["ts", "run_id", "n", "f1"]
    with p.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(old)
        w.writerow(["t", "a", "204", "0.5"])
    log.append(dict(run_id="b", n=28, f1=0.1, secs=3.0), p)
    rows = list(csv.DictReader(p.open()))
    assert list(rows[0]) == log.COLS
    assert rows[0]["f1"] == "0.5" and rows[1]["secs"] == "3.0"
    assert log.done(p) == {("a", 204), ("b", 28)}


def test_plan_skips_done_dedupes_and_respects_zero_shot():
    c = dict(name="p3", models=["m"], shots=[0, 2], seeds=[42, 1],
             strategies=["random", "hindi"], label_langs=["en"], calibs=["cf"])
    langs = ["hin_Deva", "bho_Deva"]
    n = {l: 204 for l in langs}
    todo = run_icl.plan(c, langs, set(), n, False)
    ids = [t[-1] for t in todo]
    # k=0: 2 langs, once, strategy "none"; k=2: random x2 langs x2 seeds + hindi x1 lang x2 seeds
    assert len(todo) == 2 + 4 + 2
    assert "p3__m__hin_Deva__k0__none__en__cf__s42" in ids
    assert not any("hin_Deva__k2__hindi" in i for i in ids)
    done = {(ids[0], 204)}
    assert len(run_icl.plan(c, langs, done, n, False)) == len(todo) - 1
    assert len(run_icl.plan(c, langs, {(ids[0], 28)}, n, False)) == len(todo)   # smoke rows don't count


def test_plan_phase1_config_keeps_old_ids():
    c = dict(name="p1_replication", models=["bigscience/bloom-560m"], shots=[0, 2], seeds=[42],
             strategy="random", demo_lang="same", label_lang="en", calib="none")
    ids = [t[-1] for t in run_icl.plan(c, ["eng_Latn"], set(), {"eng_Latn": 204}, False)]
    assert ids == ["p1_replication__bloom-560m__eng_Latn__k0__random__s42",
                   "p1_replication__bloom-560m__eng_Latn__k2__random__s42"]
