"""Batch calibration (Zhou et al., ICLR 2024), applied post hoc to saved label scores.

For one run (one fixed prompt), subtract each label's mean score over the run's test
inputs, then take the argmax. Uses test inputs only, never their labels. It removes any
bias that is constant across the run (label prior, recency of the last demo), which is
why it suits fast mode (one prompt per run) and not per-sentence demo orders.
"""

import numpy as np


def batch_calibrate(scores):
    s = np.asarray(scores, dtype=float)
    return s - s.mean(axis=0, keepdims=True)


def parse_scores(col):
    """The 'scores' column of a preds CSV ('a;b;c' per row) -> (n, labels) array."""
    return np.array([[float(v) for v in x.split(";")] for x in col])
