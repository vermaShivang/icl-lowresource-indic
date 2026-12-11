import numpy as np
import pytest

from icl.demos import EN, HI, demo_lang, fixed_demos, mixed_langs, topk_per_class

LABS = ["health", "sports", "travel"]


def train(lang):
    return [dict(index_id=i, category=LABS[i % 3], text=f"{lang}:{i}") for i in range(30)]


def test_mixed_langs_balanced_even_at_k1():
    ls = mixed_langs(3, 1)
    assert ls == [HI, EN, HI]
    ls = mixed_langs(7, 2)
    assert len(ls) == 14 and ls.count(HI) == ls.count(EN) == 7
    assert all({ls[2 * j], ls[2 * j + 1]} == {HI, EN} for j in range(7))


def test_fixed_demos_same_ids_different_language():
    ids = [0, 3, 1, 4, 2, 5]                     # 2 per class, label-major
    tgt = "bho_Deva"
    assert [r["text"] for r in fixed_demos("random", tgt, ids, 3, 2, train)][0] == "bho_Deva:0"
    assert all(r["text"].startswith(HI) for r in fixed_demos("hindi", tgt, ids, 3, 2, train))
    assert all(r["text"].startswith(EN) for r in fixed_demos("english", tgt, ids, 3, 2, train))
    mx = fixed_demos("mixed", tgt, ids, 3, 2, train)
    assert [r["index_id"] for r in mx] == ids
    assert [r["text"].split(":")[0] for r in mx] == mixed_langs(3, 2)
    with pytest.raises(ValueError):
        fixed_demos("retrieved", tgt, ids, 3, 2, train)


def test_topk_per_class_picks_most_similar_per_label():
    cats = ["health", "sports", "travel", "health", "sports", "travel"]
    sims = np.array([0.1, 0.9, 0.3, 0.8, 0.2, 0.4])
    assert topk_per_class(sims, cats, LABS, 1) == [3, 1, 5]
    assert topk_per_class(sims, cats, LABS, 2) == [3, 0, 1, 4, 5, 2]
    with pytest.raises(ValueError):
        topk_per_class(sims, cats, LABS, 3)


def test_demo_lang_column():
    assert demo_lang("hindi", "bho_Deva") == HI
    assert demo_lang("mixed", "bho_Deva") == "hin+eng"
    assert demo_lang("retrieved", "mai_Deva") == "mai_Deva"
