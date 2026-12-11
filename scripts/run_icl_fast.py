"""Fast mode of run_icl.py: fixed demo order per seed + cached demo prefix.

Same configs, same run planning, logging and resume as scripts/run_icl.py (which is
unchanged). Differences, by design:
  * phase name gets a "_fast" suffix (p3 -> p3_fast), so results never mix;
  * demo order is fixed per seed instead of reshuffled per test sentence;
  * the instruction + demos prefix is computed once per run and reused;
  * calibration runs once per run (once per sentence for retrieved demos).
The first run of each (model, k) compares cached and full scoring on 2 sentences
and stops if they differ.

    python scripts/run_icl_fast.py --config configs/rq1_shots.yaml --models Qwen/Qwen2.5-1.5B --n-test 28 --out results/smoke_fast.csv
    python scripts/run_icl_fast.py --config configs/rq1_shots.yaml --models Qwen/Qwen2.5-1.5B
"""

import argparse
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_icl import as_list, model_dtype, plan  # noqa: E402

from icl import log, metrics  # noqa: E402
from icl.data import coverage, labels, load  # noqa: E402
from icl.demos import demo_lang, fixed_demos, fixed_ids, topk_per_class  # noqa: E402
from icl.fast import order, prefix  # noqa: E402
from icl.prompts import CF, fmt, sample  # noqa: E402


def fast_name(name):
    return name if name.endswith("_fast") else name + "_fast"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--labels", default="configs/labels.yaml")
    ap.add_argument("--n-test", type=int)
    ap.add_argument("--out", default="results/runs.csv")
    ap.add_argument("--seeds", type=int, nargs="+")
    ap.add_argument("--models", nargs="+")
    ap.add_argument("--langs", nargs="+")
    ap.add_argument("--dtype")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    c = yaml.safe_load(open(a.config, encoding="utf-8"))
    for key in ("seeds", "models", "langs"):
        c[key] = getattr(a, key) or c[key]
    c["name"] = fast_name(c["name"])
    cov = coverage(c["langs"])
    langs = [l for l in c["langs"] if cov[l]]
    if len(langs) < len(c["langs"]):
        print("missing in SIB-200, skipped:", [l for l in c["langs"] if not cov[l]])

    train = lambda l: load(l)["train"]
    ref = langs[0]
    labs = labels(train(ref))
    verbs = yaml.safe_load(open(a.labels, encoding="utf-8"))
    for ll in as_list(c, "label_langs", "label_lang", "en"):
        if set(verbs[ll]) != set(labs):
            raise SystemExit(f"labels.yaml '{ll}' keys {sorted(verbs[ll])} != dataset labels {labs}")
    norm, bs = c.get("norm", "sum"), c.get("batch", 7)
    tests = {l: sample(load(l)["test"], a.n_test, seed=0) for l in langs}
    todo = plan(c, langs, log.done(a.out), {l: len(t) for l, t in tests.items()}, a.force)
    print(f"{len(todo)} runs to do ({c['name']}, fast mode)")
    if a.dry_run:
        for t in todo:
            print("  ", t[-1])
        return
    if not todo:
        return

    from icl.fast import Cached, check
    from icl.scoring import ctx_len, load_model, score
    ret, checked = None, set()
    for m in dict.fromkeys(t[0] for t in todo):
        dt = model_dtype(c, m, a.dtype)
        tok, mdl, dev = load_model(m, dtype=dt)
        L, C = ctx_len(mdl), Cached(tok, mdl, dev)
        tol = 0.02 if dt == "float32" else 0.15
        for i, (_, ll, cal, k, st, seed, lang, rid) in enumerate(t for t in todo if t[0] == m):
            t0 = time.time()
            verb = {y: verbs[ll][y] for y in labs}
            vs = [verb[y] for y in labs]
            full = lambda p: score(tok, mdl, dev, p, vs, norm, bs)
            te = tests[lang]
            fb = 0

            def scored(x):
                nonlocal fb
                s = C.score(x, vs, norm)
                if s is None:                  # boundary token merge: score the full prompt instead
                    fb += 1
                    s = full(C.pt + fmt(x))
                return s

            if st == "retrieved":
                if ret is None:
                    from icl.retrieve import Retriever
                    ret = Retriever(c.get("retriever", "intfloat/multilingual-e5-base"))
                tr = train(lang)
                etr = ret.get(lang, "train", tr)
                allt = load(lang)["test"]
                ete = ret.get(lang, "test", allt)
                pos = {r["index_id"]: j for j, r in enumerate(allt)}
                cats = [r["category"] for r in tr]
            else:
                ids = fixed_ids(train(ref), labs, k, seed)
                demos = order(fixed_demos(st, lang, ids, len(labs), k, train) if k else [], seed)
                C.set_prefix(prefix(demos, verb))
                if (m, k) not in checked:
                    d = check(C, full, [r["text"] for r in te[:2]], vs, norm, tol)
                    checked.add((m, k))
                    print(f"    check {m.split('/')[-1]} k={k}: max |fast - full| = {d:.5f} (ok)")
                cf = scored(CF) if cal == "cf" else None
            gold, pred, sc, ntok, over = [], [], [], [], 0
            for r in te:
                if st == "retrieved":
                    q = ete[pos[r["index_id"]]]
                    demos = order([tr[j] for j in topk_per_class(etr @ q, cats, labs, k)], seed)
                    C.set_prefix(prefix(demos, verb))
                    if (m, k, st) not in checked:
                        d = check(C, full, [r["text"]], vs, norm, tol)
                        checked.add((m, k, st))
                        print(f"    check {m.split('/')[-1]} k={k} retrieved: max |fast - full| = {d:.5f} (ok)")
                    cf = scored(CF) if cal == "cf" else None
                n = len(tok(C.pt + fmt(r["text"]))["input_ids"])
                ntok.append(n)
                over += n + 16 > L
                s = scored(r["text"])
                if cf is not None:
                    s = [u - v for u, v in zip(s, cf)]
                sc.append(s)
                pred.append(labs[int(np.argmax(s))])
                gold.append(r["category"])
            top, cnt = Counter(pred).most_common(1)[0]
            share = cnt / len(pred)
            f1 = metrics.macro_f1(gold, pred, labs)
            lo, hi = metrics.boot_ci(gold, pred, labs)
            secs = time.time() - t0
            row = dict(run_id=rid, phase=c["name"], model=m, lang=lang, k=k, strategy=st,
                       demo_lang=demo_lang(st, lang), label_lang=ll, norm=norm, calib=cal,
                       seed=seed, n=len(gold), f1=round(f1, 4), f1_lo=round(lo, 4),
                       f1_hi=round(hi, 4), acc=round(metrics.acc(gold, pred), 4),
                       majority_f1=round(metrics.majority_f1(gold, labs), 4),
                       avg_tok=int(np.mean(ntok)), over_ctx=over, top_pred=top,
                       top_share=round(share, 3), secs=round(secs, 1))
            log.append(row, a.out)
            log.save_preds(rid, [r["index_id"] for r in te], gold, pred, sc)
            warn = "  <-- WARNING: near-constant predictions" if share > 0.9 else ""
            fbs = f" fallback={fb}" if fb else ""
            print(f"[{i + 1}] {m.split('/')[-1]:14s} {lang} k={k} {st:9s} {ll} {cal:4s} s={seed} "
                  f"F1={f1:.3f} [{lo:.3f},{hi:.3f}] top={top} ({share:.0%}) "
                  f"tok={int(np.mean(ntok))} over={over} {secs:.0f}s{fbs}{warn}", flush=True)
        del mdl, C
        try:
            import torch
            torch.cuda.empty_cache()
        except Exception:
            pass


if __name__ == "__main__":
    main()
