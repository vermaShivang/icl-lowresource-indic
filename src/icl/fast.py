"""Fast scoring for scripts/run_icl_fast.py (Phase 3 fast mode).

Differences from the standard runner (scripts/run_icl.py + icl/scoring.py, both unchanged):
  * demo order is fixed per seed (not reshuffled per test sentence), so the
    instruction + demos prefix is identical for every sentence in a run;
  * that prefix is run through the model once and its KV cache is reused;
  * the calibration ("N/A") query reuses the same cache, so it costs one short pass.

Scores are the same quantity as icl.scoring.score for the same prompt string;
check() compares the two on a few sentences at run time.
"""

import copy
import inspect
import random

from icl.prompts import fmt, head


def order(demos, seed):
    """One fixed demo order per seed (same shuffle as prompts.build with seed f'{seed}-fixed')."""
    d = list(demos)
    random.Random(f"{seed}-fixed").shuffle(d)
    return d


def prefix(demos, verb):
    """Instruction + demos, i.e. the prompt without the query."""
    return head(verb) + "".join(fmt(r["text"], verb[r["category"]]) for r in demos)


def cache_kw(mdl):
    """Name of the forward() argument that takes a KV cache.

    transformers 5.x renamed past_key_values -> cache (the old name is removed in 5.40);
    older versions only know past_key_values.
    """
    try:
        ps = inspect.signature(getattr(mdl, "forward", mdl)).parameters
    except (TypeError, ValueError):
        return "past_key_values"
    return "cache" if "cache" in ps else "past_key_values"


def get_cache(out):
    """The KV cache from a model output, under its new or old name."""
    for name in ("cache", "past_key_values"):
        c = getattr(out, name, None)
        if c is not None:
            return c
    raise AttributeError("model output has no cache (cache / past_key_values)")


class Cached:
    """Score labels after a cached prefix. Use set_prefix() once per demo set, then score()."""

    def __init__(self, tok, mdl, dev):
        import torch
        self.t, self.tok, self.mdl, self.dev = torch, tok, mdl, dev
        self.kw = cache_kw(mdl)
        self.pt = self.pids = self.cache = None

    def _run(self, ids, cache):
        t = self.t
        out = self.mdl(input_ids=t.tensor([ids], device=self.dev), use_cache=True, **{self.kw: cache})
        return out.logits[0].float().log_softmax(-1), get_cache(out)

    def set_prefix(self, text):
        with self.t.no_grad():
            self.pt = text
            self.pids = self.tok(text)["input_ids"]
            out = self.mdl(input_ids=self.t.tensor([self.pids], device=self.dev), use_cache=True)
            self.cache = get_cache(out)

    def score(self, x, labels, norm="sum"):
        """Label log-probs for query x, or None if the query does not tokenise as a clean suffix."""
        with self.t.no_grad():
            ids = self.tok(self.pt + fmt(x))["input_ids"]
            n = len(self.pids)
            if len(ids) <= n or ids[:n] != self.pids:
                return None                               # token merge at the boundary: caller falls back
            z, c = self._run(ids[n:], copy.deepcopy(self.cache))
            first = z[-1]
            out = []
            for y in labels:
                l = self.tok(" " + y, add_special_tokens=False)["input_ids"]
                lp = [first[l[0]].item()]
                if len(l) > 1:
                    zz, _ = self._run(l[:-1], copy.deepcopy(c))
                    lp += [zz[j, tid].item() for j, tid in enumerate(l[1:])]
                out.append(sum(lp) / len(lp) if norm == "mean" else sum(lp))
            if not all(abs(v) < float("inf") for v in out):
                raise FloatingPointError(f"non-finite label scores {out}")
            return out


def check(cached, full_score, xs, labels, norm, tol):
    """Max |cached - full| over queries xs; raises if above tol. full_score(prompt) -> scores."""
    worst = 0.0
    for x in xs:
        a = cached.score(x, labels, norm)
        if a is None:
            continue
        b = full_score(cached.pt + fmt(x))
        worst = max(worst, max(abs(u - v) for u, v in zip(a, b)))
    if worst > tol:
        raise RuntimeError(f"fast scoring differs from full scoring by {worst:.4f} (> {tol}); "
                           "use scripts/run_icl.py for this model")
    return worst
