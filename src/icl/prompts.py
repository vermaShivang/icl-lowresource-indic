"""Demo selection and prompt building. Pure Python, no model needed."""

import random


def pick_ids(train, labels, k, seed):
    """k demo ids per class, chosen once so every language gets the same sentences."""
    rng, ids = random.Random(seed), []
    for y in labels:
        pool = sorted(r["index_id"] for r in train if r["category"] == y)
        if len(pool) < k:
            raise ValueError(f"only {len(pool)} train rows for '{y}', need {k}")
        ids += rng.sample(pool, k)
    return ids


def sample(rows, n, seed=0):
    """Stratified, seeded subset: shuffle each class, then take classes round-robin.

    SIB-200 test rows are sorted by category, so rows[:n] would be a single class.
    """
    if not n or n >= len(rows):
        return list(rows)
    rng, by = random.Random(seed), {}
    for r in rows:
        by.setdefault(r["category"], []).append(r)
    qs = [by[y] for y in sorted(by)]
    for q in qs:
        rng.shuffle(q)
    out, i = [], 0
    while len(out) < n:
        q = qs[i % len(qs)]
        if q:
            out.append(q.pop())
        i += 1
    return out


def rows_by_id(rows, ids):
    m = {r["index_id"]: r for r in rows}
    miss = [i for i in ids if i not in m]
    if miss:
        raise KeyError(f"demo ids missing in this language: {miss[:5]}")
    return [m[i] for i in ids]


def head(verb):
    return "Classify the topic of the text as one of: " + ", ".join(verb.values()) + ".\n\n"


def fmt(text, y=None):
    return f"Text: {text}\nTopic:" + (f" {y}\n\n" if y is not None else "")


CF = "N/A"   # content-free input for contextual calibration (Zhao et al., 2021)


def build(x, demos, verb, seed):
    """Prompt = instruction + shuffled demos + query. Order depends only on seed."""
    d = list(demos)
    random.Random(seed).shuffle(d)
    return head(verb) + "".join(fmt(r["text"], verb[r["category"]]) for r in d) + fmt(x)
