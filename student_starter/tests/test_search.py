"""Tests for Tasks 2 and 3 (search.py). Run with:  python -m pytest tests"""

import numpy as np
import pytest

from dataset_loader import DatasetEntry
from dtw import dtw_distance
from search import IndexedSearcher, LSHIndex, NaiveSearcher


def make_dataset(n=40, d=6, seed=0):
    rng = np.random.default_rng(seed)
    out = []
    for i in range(n):
        f = rng.normal(size=(rng.integers(8, 20), d)) + (i % 4)      # 4 loose "species"
        out.append(DatasetEntry(f"c{i}", f"sp{i % 4}", f, np.concatenate([f.mean(0), f.std(0)])))
    return out


# ---- Task 2: NaiveSearcher ----

def test_naive_returns_k_sorted_by_dtw():
    data = make_dataset()
    q = data[7]
    res = NaiveSearcher(data).query(q.features, k=5)
    assert len(res) == 5
    dists = [d for _, d in res]
    assert dists == sorted(dists)
    for entry, d in res:
        assert d == pytest.approx(dtw_distance(q.features, entry.features))


def test_naive_finds_exact_copy_first():
    data = make_dataset()
    res = NaiveSearcher(data).query(data[11].features, k=3)
    assert res[0][0].clip_id == "c11"
    assert res[0][1] == pytest.approx(0.0)


def test_naive_matches_full_sort():
    data = make_dataset(n=25)
    q = make_dataset(n=1, seed=9)[0]
    want = sorted(data, key=lambda e: dtw_distance(q.features, e.features))[:4]
    got = [e for e, _ in NaiveSearcher(data).query(q.features, k=4)]
    assert [e.clip_id for e in got] == [e.clip_id for e in want]


def test_naive_k_larger_than_dataset():
    data = make_dataset(n=3)
    assert len(NaiveSearcher(data).query(data[0].features, k=10)) == 3


# ---- Task 3: LSHIndex ----

def test_hash_is_an_int_in_range():
    idx = LSHIndex(dim=12, num_tables=3, num_hyperplanes=8, seed=0)
    v = np.random.default_rng(0).normal(size=12)
    for t in range(3):
        h = idx._hash(v, t)
        assert isinstance(h, (int, np.integer))
        assert 0 <= h < 2 ** 8


def test_same_seed_same_buckets():
    rng = np.random.default_rng(1)
    V = rng.normal(size=(30, 12))
    a = LSHIndex(12, 4, 6, seed=42)
    b = LSHIndex(12, 4, 6, seed=42)
    for v in V:
        for t in range(4):
            assert a._hash(v, t) == b._hash(v, t)


def test_identical_vectors_share_every_bucket():
    idx = LSHIndex(12, 5, 10, seed=3)
    v = np.random.default_rng(2).normal(size=12)
    for t in range(5):
        assert idx._hash(v, t) == idx._hash(v.copy(), t)


def test_candidates_contain_self_and_are_subset():
    rng = np.random.default_rng(4)
    V = rng.normal(size=(200, 12))
    ids = [f"v{i}" for i in range(200)]
    idx = LSHIndex(12, 4, 6, seed=0)
    idx.build(ids, V)
    for i in range(0, 200, 17):
        c = idx.candidates(V[i])
        assert ids[i] in c
        assert c <= set(ids)


def test_more_bits_fewer_candidates():
    rng = np.random.default_rng(5)
    V = rng.normal(size=(500, 12))
    ids = [str(i) for i in range(500)]
    sizes = []
    for k in (2, 12):
        idx = LSHIndex(12, 2, k, seed=0)
        idx.build(ids, V)
        sizes.append(np.mean([len(idx.candidates(v)) for v in V[:50]]))
    assert sizes[1] < sizes[0]


# ---- Task 3: IndexedSearcher ----

def test_indexed_results_are_real_and_sorted():
    data = make_dataset()
    s = IndexedSearcher(data, num_tables=4, num_hyperplanes=4)
    q = data[5]
    res = s.query(q.features, q.summary, k=5)
    assert 1 <= len(res) <= 5
    dists = [d for _, d in res]
    assert dists == sorted(dists)
    ids = {e.clip_id for e in data}
    for entry, d in res:
        assert entry.clip_id in ids
        assert d == pytest.approx(dtw_distance(q.features, entry.features))


def test_indexed_finds_exact_copy_first():
    data = make_dataset()
    s = IndexedSearcher(data, num_tables=4, num_hyperplanes=6)
    res = s.query(data[20].features, data[20].summary, k=3)
    assert res[0][0].clip_id == "c20"
    assert res[0][1] == pytest.approx(0.0)


def test_indexed_never_beats_naive():
    data = make_dataset(n=60)
    q = make_dataset(n=1, seed=8)[0]
    naive = NaiveSearcher(data).query(q.features, k=1)[0][1]
    res = IndexedSearcher(data, num_tables=2, num_hyperplanes=8).query(q.features, q.summary, k=1)
    if res:
        assert res[0][1] >= naive - 1e-9
