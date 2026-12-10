from icl.metrics import acc, boot_ci, macro_f1, majority_f1

LABS = ["a", "b", "c"]


def test_perfect_and_majority():
    g = ["a", "b", "c", "a"]
    assert macro_f1(g, g, LABS) == 1.0
    assert acc(g, g) == 1.0
    # majority = "a": F1 for a = 2*0.5*1/(1.5) = 0.667, b and c = 0
    assert abs(majority_f1(g, LABS) - (2 / 3) / 3) < 1e-9


def test_boot_ci_brackets_point_estimate():
    g = ["a", "b", "c"] * 20
    p = ["a", "b", "a"] * 20
    f = macro_f1(g, p, LABS)
    lo, hi = boot_ci(g, p, LABS, n=300)
    assert lo <= f <= hi
