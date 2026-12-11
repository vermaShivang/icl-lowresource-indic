"""Demo strategies for Phase 3 (RQ2). Pure Python/numpy, no model needed.

All non-retrieved strategies use the SAME sentence ids (k per class, chosen once
per seed); only the language the demo text comes from changes. SIB-200 is
parallel, so this isolates the effect of demo language from demo content.

    random    demos in the test language
    hindi     the same sentences in Hindi
    english   the same sentences in English
    mixed     the same sentences, alternating Hindi and English
    retrieved k most similar train sentences per class, in the test language
"""

import numpy as np

from icl.prompts import pick_ids, rows_by_id

HI, EN = "hin_Deva", "eng_Latn"
FIXED = ("random", "hindi", "english", "mixed")
STRATEGIES = FIXED + ("retrieved",)


def demo_lang(strategy, lang):
    """What to log in the demo_lang column."""
    return {"random": lang, "hindi": HI, "english": EN, "mixed": "hin+eng",
            "retrieved": lang, "none": lang}[strategy]


def mixed_langs(n_labels, k):
    """Language per demo id, ids ordered as pick_ids returns them (label-major).

    Class j, demo i -> Hindi if (i + j) is even, else English, so each class and
    the prompt as a whole get a near-even split even when k = 1.
    """
    return [HI if (i + j) % 2 == 0 else EN for j in range(n_labels) for i in range(k)]


def fixed_demos(strategy, lang, ids, n_labels, k, train):
    """Demo rows for the fixed strategies. train(lang) -> list of train rows."""
    if strategy == "random":
        return rows_by_id(train(lang), ids)
    if strategy in ("hindi", "english"):
        return rows_by_id(train(HI if strategy == "hindi" else EN), ids)
    if strategy == "mixed":
        ls = mixed_langs(n_labels, k)
        return [rows_by_id(train(l), [i])[0] for i, l in zip(ids, ls)]
    raise ValueError(f"not a fixed strategy: {strategy}")


def topk_per_class(sims, cats, labels, k):
    """Indices of the k most similar rows of each class (most similar first within class)."""
    cats, out = np.asarray(cats), []
    for y in labels:
        idx = np.flatnonzero(cats == y)
        if len(idx) < k:
            raise ValueError(f"only {len(idx)} rows for '{y}', need {k}")
        out += idx[np.argsort(-sims[idx], kind="stable")[:k]].tolist()
    return out


def fixed_ids(train_ref, labels, k, seed):
    return pick_ids(train_ref, labels, k, seed) if k else []
