import pytest

from icl.prompts import build, pick_ids, rows_by_id, sample

LABS = ["health", "sports", "travel"]
TRAIN = [dict(index_id=i, category=LABS[i % 3], text=f"t{i}") for i in range(30)]
VERB = {y: y for y in LABS}


def test_pick_ids_k_per_class_and_deterministic():
    a = pick_ids(TRAIN, LABS, 2, seed=1)
    assert len(a) == 6
    cats = [next(r["category"] for r in TRAIN if r["index_id"] == i) for i in a]
    assert all(cats.count(y) == 2 for y in LABS)
    assert a == pick_ids(TRAIN, LABS, 2, seed=1)
    assert pick_ids(TRAIN, LABS, 0, seed=1) == []


def test_pick_ids_too_few():
    with pytest.raises(ValueError):
        pick_ids(TRAIN, LABS, 11, seed=0)


def test_rows_by_id_parallel_and_missing():
    other = [dict(r, text=r["text"] + "_hi") for r in TRAIN]
    got = rows_by_id(other, [3, 7])
    assert [r["text"] for r in got] == ["t3_hi", "t7_hi"]
    with pytest.raises(KeyError):
        rows_by_id(other, [999])


def test_build_zero_shot_ends_with_query():
    p = build("query text", [], VERB, seed=0)
    assert p.startswith("Classify the topic of the text as one of: health, sports, travel.")
    assert p.endswith("Text: query text\nTopic:")


def test_build_shuffle_depends_only_on_seed():
    demos = rows_by_id(TRAIN, [0, 1, 2, 3])
    a = build("q", demos, VERB, seed="42-5")
    assert a == build("q", demos, VERB, seed="42-5")
    assert all(f"Text: t{i}\nTopic: {LABS[i % 3]}\n\n" in a for i in range(4))


def test_build_uses_verbaliser():
    hi = {"health": "स्वास्थ्य", "sports": "खेल", "travel": "यात्रा"}
    p = build("q", rows_by_id(TRAIN, [1]), hi, seed=0)
    assert "Topic: खेल" in p and "खेल, यात्रा" in p


def test_sample_is_stratified_seeded_and_full_when_n_none():
    rows = sorted(TRAIN, key=lambda r: r["category"])      # sorted like SIB-200 test
    s = sample(rows, 9, seed=0)
    assert len(s) == 9 and len({r["index_id"] for r in s}) == 9
    assert all(sum(r["category"] == y for r in s) == 3 for y in LABS)
    assert [r["index_id"] for r in s] == [r["index_id"] for r in sample(rows, 9, seed=0)]
    assert sample(rows, None) == rows and len(sample(rows, 100)) == 30
