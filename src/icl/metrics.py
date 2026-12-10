"""Metrics: macro F1, accuracy, majority-class floor, bootstrap confidence interval."""

import numpy as np
from sklearn.metrics import f1_score


def macro_f1(gold, pred, labels):
    return float(f1_score(gold, pred, average="macro", labels=labels, zero_division=0))


def acc(gold, pred):
    return float(np.mean(np.asarray(gold) == np.asarray(pred)))


def majority_f1(gold, labels):
    top = max(sorted(set(gold)), key=list(gold).count)
    return macro_f1(gold, [top] * len(gold), labels)


def boot_ci(gold, pred, labels, n=1000, a=0.05, seed=0):
    """Percentile bootstrap CI for macro F1 over test items."""
    g, p, rng = np.asarray(gold), np.asarray(pred), np.random.default_rng(seed)
    xs = [macro_f1(g[i], p[i], labels) for i in (rng.integers(0, len(g), len(g)) for _ in range(n))]
    return float(np.quantile(xs, a / 2)), float(np.quantile(xs, 1 - a / 2))
