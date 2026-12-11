"""Run ICL experiments from a YAML config (Phase 1 and Phase 3-4).

    python scripts/run_icl.py --config configs/rq1_shots.yaml --n-test 28      # smoke test
    python scripts/run_icl.py --config configs/rq1_shots.yaml                  # full run
    python scripts/run_icl.py --config configs/rq1_shots.yaml --models Qwen/Qwen2.5-1.5B --dry-run

Runs already in the output CSV (same run_id and n) are skipped, so an interrupted
Colab session can simply be re-run. Use --force to redo them.

Config keys: name, models, langs, shots (demos per class), seeds, and
  strategies: [random, hindi, english, mixed, retrieved]     (Phase 3)
  label_langs: [en, hi]        calibs: [none, cf]
  dtype: float32 | {default: float32, Qwen/Qwen2.5-3B: float16}
Phase 1 configs (strategy / label_lang / calib as single values) still work unchanged.
"""

import argparse
import time
from collections import Counter

import numpy as np
import yaml

from icl import log, metrics
from icl.data import coverage, labels, load
from icl.demos import EN, HI, demo_lang, fixed_demos, fixed_ids, topk_per_class
from icl.prompts import CF, build, sample


def as_list(c, many, one, default):
    v = c.get(many, c.get(one, default))
    return v if isinstance(v, list) else [v]


def plan(c, langs, done, n_expect, force):
    """All (model, label_lang, calib, k, strategy, seed, lang, run_id) still to run."""
    legacy = "strategies" not in c
    if legacy and c.get("demo_lang", "same") != "same":
        raise SystemExit("Phase 1 configs support demo_lang: same only; use strategies: [hindi] etc.")
    strats = as_list(c, "strategies", "strategy", "random")
    out = []
    for m in c["models"]:
        for ll in as_list(c, "label_langs", "label_lang", "en"):
            for cal in as_list(c, "calibs", "calib", "none"):
                for k in c["shots"]:
                    sts, seeds = (strats, c["seeds"]) if k else (
                        ["random" if legacy else "none"], c["seeds"][:1])
                    for st in sts:
                        for seed in seeds:
                            for lang in langs:
                                if (st, lang) in (("hindi", HI), ("english", EN)):
                                    continue          # identical to "random" for that language
                                rid = (log.run_id(c["name"], m, lang, k, st, seed) if legacy else
                                       log.run_id(c["name"], m, lang, k, st, seed, ll, cal))
                                if force or (rid, n_expect[lang]) not in done:
                                    out.append((m, ll, cal, k, st, seed, lang, rid))
    return out


def model_dtype(c, m, override):
    d = override or c.get("dtype", "float32")
    return d.get(m, d.get("default", "float32")) if isinstance(d, dict) else d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--labels", default="configs/labels.yaml")
    ap.add_argument("--n-test", type=int)
    ap.add_argument("--out", default="results/runs.csv")
    ap.add_argument("--seeds", type=int, nargs="+", help="override the config's seeds")
    ap.add_argument("--models", nargs="+", help="override the config's models")
    ap.add_argument("--langs", nargs="+", help="override the config's languages")
    ap.add_argument("--dtype", help="override the config's dtype for every model")
    ap.add_argument("--force", action="store_true", help="re-run runs already in --out")
    ap.add_argument("--dry-run", action="store_true", help="list the runs and exit")
    a = ap.parse_args()

    c = yaml.safe_load(open(a.config, encoding="utf-8"))
    for key in ("seeds", "models", "langs"):
        c[key] = getattr(a, key) or c[key]
    cov = coverage(c["langs"])
    langs = [l for l in c["langs"] if cov[l]]
    if len(langs) < len(c["langs"]):
        print("missing in SIB-200, skipped:", [l for l in c["langs"] if not cov[l]])

    train = lambda l: load(l)["train"]
    ref = langs[0]                       # demo ids; identical for every language (parallel data)
    labs = labels(train(ref))
    verbs = yaml.safe_load(open(a.labels, encoding="utf-8"))
    for ll in as_list(c, "label_langs", "label_lang", "en"):
        if set(verbs[ll]) != set(labs):
            raise SystemExit(f"labels.yaml '{ll}' keys {sorted(verbs[ll])} != dataset labels {labs}")
    norm, bs = c.get("norm", "sum"), c.get("batch", 7)
    tests = {l: sample(load(l)["test"], a.n_test, seed=0) for l in langs}
    todo = plan(c, langs, log.done(a.out), {l: len(t) for l, t in tests.items()}, a.force)
    print(f"{len(todo)} runs to do ({c['name']})")
    if a.dry_run:
        for t in todo:
            print("  ", t[-1])
        return
    if not todo:
        return

    from icl.scoring import ctx_len, load_model, score
    ret = None
    for m in dict.fromkeys(t[0] for t in todo):
        tok, mdl, dev = load_model(m, dtype=model_dtype(c, m, a.dtype))
        L = ctx_len(mdl)
        for i, (_, ll, cal, k, st, seed, lang, rid) in enumerate(t for t in todo if t[0] == m):
            t0 = time.time()
            verb = {y: verbs[ll][y] for y in labs}
            vs = [verb[y] for y in labs]
            te = tests[lang]
            if st == "retrieved":
                if ret is None:
                    from icl.retrieve import Retriever
                    ret = Retriever(c.get("retriever", "intfloat/multilingual-e5-base"))
                tr = train(lang)
                etr = ret.get(lang, "train", tr)
                full = load(lang)["test"]
                ete = ret.get(lang, "test", full)
                pos = {r["index_id"]: j for j, r in enumerate(full)}
                cats = [r["category"] for r in tr]
            else:
                ids = fixed_ids(train(ref), labs, k, seed)
                fixed = fixed_demos(st, lang, ids, len(labs), k, train) if k else []
            gold, pred, sc, ntok, over = [], [], [], [], 0
            for r in te:
                if st == "retrieved":
                    demos = [tr[j] for j in topk_per_class(etr @ ete[pos[r["index_id"]]], cats, labs, k)]
                else:
                    demos = fixed
                o = f"{seed}-{r['index_id']}"
                pr = build(r["text"], demos, verb, o)
                n = len(tok(pr)["input_ids"])
                ntok.append(n)
                over += n + 16 > L
                s = score(tok, mdl, dev, pr, vs, norm, bs)
                if cal == "cf":   # same demos and order, content-free query
                    cf = score(tok, mdl, dev, build(CF, demos, verb, o), vs, norm, bs)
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
            print(f"[{i + 1}] {m.split('/')[-1]:14s} {lang} k={k} {st:9s} {ll} {cal:4s} s={seed} "
                  f"F1={f1:.3f} [{lo:.3f},{hi:.3f}] top={top} ({share:.0%}) "
                  f"tok={int(np.mean(ntok))} over={over} {secs:.0f}s{warn}", flush=True)
        del mdl
        try:
            import torch
            torch.cuda.empty_cache()
        except Exception:
            pass


if __name__ == "__main__":
    main()
