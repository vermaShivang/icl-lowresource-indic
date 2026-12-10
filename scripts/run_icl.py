"""Run ICL experiments from a YAML config (Phase 1 now, Phase 3-4 later).

    python scripts/run_icl.py --config configs/replication.yaml --n-test 20
    python scripts/run_icl.py --config configs/replication.yaml
"""

import argparse
from collections import Counter

import numpy as np
import yaml

from icl import log, metrics
from icl.data import coverage, labels, load
from icl.prompts import CF, build, pick_ids, rows_by_id, sample
from icl.scoring import ctx_len, load_model, score


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--labels", default="configs/labels.yaml")
    ap.add_argument("--n-test", type=int)
    ap.add_argument("--out", default="results/runs.csv")
    ap.add_argument("--seeds", type=int, nargs="+", help="override the config's seeds")
    ap.add_argument("--models", nargs="+", help="override the config's models")
    a = ap.parse_args()

    c = yaml.safe_load(open(a.config, encoding="utf-8"))
    c["seeds"] = a.seeds or c["seeds"]
    c["models"] = a.models or c["models"]
    cov = coverage(c["langs"])
    langs = [l for l in c["langs"] if cov[l]]
    if len(langs) < len(c["langs"]):
        print("missing in SIB-200, skipped:", [l for l in c["langs"] if not cov[l]])

    ref = langs[0]                       # demo ids are drawn here; SIB-200 is parallel
    labs = labels(load(ref)["train"])
    verb = yaml.safe_load(open(a.labels, encoding="utf-8"))[c.get("label_lang", "en")]
    if set(verb) != set(labs):
        raise SystemExit(f"labels.yaml keys {sorted(verb)} != dataset labels {labs}")
    verb = {y: verb[y] for y in labs}
    vs = [verb[y] for y in labs]
    dl, strat = c.get("demo_lang", "same"), c.get("strategy", "random")
    norm, bs = c.get("norm", "sum"), c.get("batch", 7)
    cal = c.get("calib", "none")          # none | cf (contextual calibration)

    for m in c["models"]:
        tok, mdl, dev = load_model(m, dtype=c.get("dtype", "float32"))
        L = ctx_len(mdl)
        for seed in c["seeds"]:
            for k in c["shots"]:
                if k == 0 and seed != c["seeds"][0]:
                    continue                 # zero-shot does not depend on the seed
                ids = pick_ids(load(ref)["train"], labs, k, seed) if k else []
                for lang in langs:
                    src = lang if dl == "same" else dl
                    demos = rows_by_id(load(src)["train"], ids)
                    te = sample(load(lang)["test"], a.n_test, seed=0)
                    gold, pred, sc, ntok, over = [], [], [], [], 0
                    for r in te:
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
                    rid = log.run_id(c["name"], m, lang, k, strat, seed)
                    row = dict(run_id=rid, phase=c["name"], model=m, lang=lang, k=k, strategy=strat,
                               demo_lang=src, label_lang=c.get("label_lang", "en"), norm=norm, calib=cal,
                               seed=seed, n=len(gold), f1=round(f1, 4), f1_lo=round(lo, 4),
                               f1_hi=round(hi, 4), acc=round(metrics.acc(gold, pred), 4),
                               majority_f1=round(metrics.majority_f1(gold, labs), 4),
                               avg_tok=int(np.mean(ntok)), over_ctx=over,
                               top_pred=top, top_share=round(share, 3))
                    log.append(row, a.out)
                    log.save_preds(rid, [r["index_id"] for r in te], gold, pred, sc)
                    warn = "  <-- WARNING: near-constant predictions" if share > 0.9 else ""
                    print(f"{m.split('/')[-1]:16s} {lang:10s} k={k} seed={seed} "
                          f"F1={f1:.3f} [{lo:.3f},{hi:.3f}] top={top} ({share:.0%}) "
                          f"over_ctx={over}{warn}")
        del mdl
        try:
            import torch
            torch.cuda.empty_cache()
        except Exception:
            pass


if __name__ == "__main__":
    main()
