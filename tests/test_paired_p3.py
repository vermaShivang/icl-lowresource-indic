import importlib.util
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score

root = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("paired_p3", root / "scripts" / "paired_p3.py")
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)


def test_mf1_matches_sklearn_macro():
    rng = np.random.default_rng(1)
    for _ in range(50):
        g, p = rng.integers(0, 7, 60), rng.integers(0, 7, 60)
        p[:3] = 6                                   # include a label that may be missing from gold
        ref = f1_score(g, p, average="macro", labels=list(range(7)), zero_division=0)
        assert abs(mod.mf1(g, p, 7) - ref) < 1e-12


def test_comparisons_cover_all_rqs():
    c = mod.comparisons()
    assert {x[0] for x in c} == {"RQ1", "CAL", "RQ2", "RQ3"}
    assert sum(x[0] == "RQ1" for x in c) == 4 * 3 * 3
    assert all(x[4] != x[5] for x in c)
