"""SIB-200 loading. Rows are plain dicts: {index_id, category, text}."""

from functools import lru_cache

DS = "Davlan/sib200"


def coverage(langs, ds=DS):
    """Return {lang: True/False} for whether the dataset has a config for it."""
    from datasets import get_dataset_config_names
    have = set(get_dataset_config_names(ds))
    return {l: l in have for l in langs}


@lru_cache(maxsize=None)
def load(lang, ds=DS):
    """Return {split: [row, ...]} for one language."""
    from datasets import load_dataset
    d = load_dataset(ds, lang)
    return {s: [dict(index_id=r["index_id"], category=r["category"], text=r["text"]) for r in d[s]]
            for s in d}


def labels(rows):
    return sorted({r["category"] for r in rows})
