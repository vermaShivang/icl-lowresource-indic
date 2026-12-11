"""Fast mode: helpers, and Cached scoring against full-sequence scoring on a fake model.

The fake model's cache is mutated in place (like a transformers DynamicCache), so these
tests also catch a prefix cache being corrupted between sentences or labels.
"""

import importlib.util
import math
import sys
import types
from pathlib import Path

import numpy as np

from icl.fast import Cached, cache_kw, check, get_cache, order, prefix
from icl.prompts import build, fmt

V = 50


class Arr:                                        # minimal stand-in for a torch tensor
    def __init__(self, a): self.a = np.asarray(a, dtype=float)
    def float(self): return self
    def log_softmax(self, d):
        m = self.a.max(axis=d, keepdims=True)
        return Arr(self.a - m - np.log(np.exp(self.a - m).sum(axis=d, keepdims=True)))
    def __getitem__(self, i):
        if isinstance(i, tuple):
            i = tuple(x.a.astype(int) if isinstance(x, Arr) else x for x in i)
        return Arr(self.a[i])
    def item(self): return float(self.a)


class NoGrad:
    def __enter__(self): return self
    def __exit__(self, *e): return False


fake_torch = types.SimpleNamespace(tensor=lambda x, device=None: x, no_grad=NoGrad)


def logits_for(hist):
    return np.random.default_rng(hash(tuple(hist)) % 2**32).normal(size=V) * 3


class Model:
    def __call__(self, input_ids, past_key_values=None, use_cache=True):
        cache = past_key_values if past_key_values is not None else []
        out = []
        for t in input_ids[0]:
            cache.append(t)                       # in place, like DynamicCache
            out.append(logits_for(cache))
        return types.SimpleNamespace(logits=Arr([out]), past_key_values=cache)


class Tok:                                        # char-level, BOS = 0
    def __call__(self, s, add_special_tokens=True):
        return {"input_ids": ([0] if add_special_tokens else []) + [1 + ord(ch) % (V - 1) for ch in s]}


def full_score(prompt, labels):
    tok, out = Tok(), []
    p = tok(prompt)["input_ids"]
    for y in labels:
        l = tok(" " + y, add_special_tokens=False)["input_ids"]
        seq, lp = p + l, 0.0
        for j, t in enumerate(l):
            z = logits_for(seq[:len(p) + j])
            lp += z[t] - z.max() - math.log(np.exp(z - z.max()).sum())
        out.append(lp)
    return out


class NewModel(Model):                            # transformers 5.x style: cache= in, .cache out
    def __call__(self, input_ids, cache=None, use_cache=True):
        o = Model.__call__(self, input_ids, past_key_values=cache, use_cache=use_cache)
        return types.SimpleNamespace(logits=o.logits, cache=o.past_key_values)


def cached(mdl=None):
    c = Cached.__new__(Cached)
    c.t, c.tok, c.mdl, c.dev = fake_torch, Tok(), mdl or Model(), None
    c.kw = cache_kw(c.mdl)
    c.pt = c.pids = c.cache = None
    return c


VERB = {"health": "health", "sports": "sports", "science/technology": "science/technology"}
DEMOS = [dict(index_id=i, category=list(VERB)[i % 3], text=f"demo {i}") for i in range(6)]


def test_order_and_prefix_match_build_with_fixed_seed():
    d = order(DEMOS, 42)
    assert d == order(DEMOS, 42) and sorted(r["index_id"] for r in d) == list(range(6))
    assert prefix(d, VERB) + fmt("query") == build("query", DEMOS, VERB, "42-fixed")
    assert prefix([], VERB) + fmt("q") == build("q", [], VERB, 0)


def test_cached_equals_full_scoring_across_sentences_and_multitoken_labels():
    c = cached()
    c.set_prefix(prefix(order(DEMOS, 1), VERB))
    labs = list(VERB.values())
    for x in ["first query", "second, longer query", "N/A", "first query"]:
        a = c.score(x, labs)
        b = full_score(c.pt + fmt(x), labs)
        assert np.allclose(a, b), (x, a, b)
    assert c.score("first query", labs, "mean") != c.score("first query", labs, "sum")


def test_check_passes_and_raises():
    c = cached()
    c.set_prefix(prefix(DEMOS, VERB))
    labs = list(VERB.values())
    assert check(c, lambda p: full_score(p, labs), ["a", "b"], labs, "sum", 1e-6) < 1e-9
    try:
        check(c, lambda p: [v + 1 for v in full_score(p, labs)], ["a"], labs, "sum", 0.02)
        raise AssertionError("check should have raised")
    except RuntimeError:
        pass


def test_score_returns_none_on_boundary_merge():
    c = cached()
    c.set_prefix("abc")
    c.pids = c.pids[:-1] + [V + 7]                # prefix tokens no longer a prefix of the full prompt
    assert c.score("x", ["health"]) is None


def test_fast_script_names_phase_and_reuses_plan():
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root / "scripts"))
    spec = importlib.util.spec_from_file_location("run_icl_fast", root / "scripts" / "run_icl_fast.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert mod.fast_name("p3") == "p3_fast" and mod.fast_name("p3_fast") == "p3_fast"
    c = dict(name="p3_fast", models=["m"], shots=[0, 2], seeds=[42], strategies=["random"],
             label_langs=["en"], calibs=["cf"])
    ids = [t[-1] for t in mod.plan(c, ["bho_Deva"], set(), {"bho_Deva": 204}, False)]
    assert ids == ["p3_fast__m__bho_Deva__k0__none__en__cf__s42", "p3_fast__m__bho_Deva__k2__random__en__cf__s42"]


def test_cache_argument_name_old_and_new_api():
    assert cache_kw(Model()) == "past_key_values" and cache_kw(NewModel()) == "cache"
    assert get_cache(types.SimpleNamespace(cache=[1], past_key_values=None)) == [1]
    assert get_cache(types.SimpleNamespace(past_key_values=[2])) == [2]
    labs = list(VERB.values())
    for m in (Model(), NewModel()):
        c = cached(m)
        c.set_prefix(prefix(order(DEMOS, 3), VERB))
        for x in ["q one", "q two"]:
            assert np.allclose(c.score(x, labs), full_score(c.pt + fmt(x), labs))
