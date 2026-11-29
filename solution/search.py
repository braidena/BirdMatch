"""
Reference solution: search (Tasks 2 and 3).

NaiveSearcher    -- DTW against every reference clip. O(N * n * m) per query.
LSHIndex         -- random-hyperplane LSH (SimHash) over fixed-length
                    summary vectors: L tables, k bits per table.
IndexedSearcher  -- LSH candidates, then exact DTW on the candidates only.
"""

from __future__ import annotations

import heapq
from typing import Sequence

import numpy as np

from dataset_loader import DatasetEntry
from dtw import dtw_distance


# ---------------------------------------------------------------------------
# TASK 2: brute-force baseline
# ---------------------------------------------------------------------------

class NaiveSearcher:
    """DTW against every entry; return the k closest."""

    def __init__(self, dataset: Sequence[DatasetEntry]):
        self.dataset = list(dataset)

    def query(self, query_features: np.ndarray, k: int = 5) -> list[tuple[DatasetEntry, float]]:
        scored = ((dtw_distance(query_features, e.features), i) for i, e in enumerate(self.dataset))
        # nsmallest keeps a heap of size k: O(N log k) on top of the N DTW calls
        best = heapq.nsmallest(k, scored)
        return [(self.dataset[i], d) for d, i in best]


# ---------------------------------------------------------------------------
# TASK 3: scalable approximate search
# ---------------------------------------------------------------------------

class LSHIndex:
    """
    Random-hyperplane LSH. Table t has k random hyperplanes r_1..r_k; the
    bucket of v is the k-bit integer whose bit b is [r_b . v >= 0]. Two
    vectors at angle theta get the same bit with probability 1 - theta/pi,
    so the same k-bit bucket with probability (1 - theta/pi)^k.
    """

    def __init__(self, dim: int, num_tables: int = 4, num_hyperplanes: int = 8, seed: int = 0):
        self.dim = dim
        self.num_tables = num_tables
        self.num_hyperplanes = num_hyperplanes
        self.rng = np.random.default_rng(seed)
        # planes[t] is a (k, dim) matrix: one random hyperplane normal per row
        self.planes = self.rng.standard_normal((num_tables, num_hyperplanes, dim))
        self.powers = 1 << np.arange(num_hyperplanes, dtype=np.int64)
        self.tables: list[dict[int, list[str]]] = [{} for _ in range(num_tables)]

    def _hash(self, vector: np.ndarray, table_idx: int) -> int:
        bits = (self.planes[table_idx] @ vector) >= 0
        return int(bits.astype(np.int64) @ self.powers)

    def add(self, item_id: str, vector: np.ndarray) -> None:
        for t in range(self.num_tables):
            self.tables[t].setdefault(self._hash(vector, t), []).append(item_id)

    def build(self, ids: Sequence[str], vectors: np.ndarray) -> None:
        """Same result as calling add() for each item, but hashes all
        vectors for a table in one matrix product (needed at N = 10^6)."""
        vectors = np.asarray(vectors)
        for t in range(self.num_tables):
            codes = ((vectors @ self.planes[t].T) >= 0).astype(np.int64) @ self.powers
            table = self.tables[t]
            for item_id, code in zip(ids, codes.tolist()):
                table.setdefault(code, []).append(item_id)

    def candidates(self, query_vector: np.ndarray) -> set[str]:
        out: set[str] = set()
        for t in range(self.num_tables):
            out.update(self.tables[t].get(self._hash(query_vector, t), ()))
        return out


class IndexedSearcher:
    """
    LSH filter, then exact DTW rerank of the candidates.

    The summary vectors are centered (dataset mean subtracted) before
    hashing. Random hyperplanes all pass through the origin, and the std
    half of a summary vector is always positive, so without centering most
    vectors would sit in the same corner of space and share buckets.

    max_rerank (optional): if the candidate set is larger than this, keep
    only the max_rerank candidates closest by summary distance (cheap,
    O(|C| d)) before running DTW. None means DTW on every candidate, as in
    the basic two-stage design.
    """

    def __init__(self, dataset: Sequence[DatasetEntry], num_tables: int = 4, num_hyperplanes: int = 8,
                 max_rerank: int | None = None, seed: int = 0):
        self.dataset = list(dataset)
        self.by_id = {entry.clip_id: entry for entry in self.dataset}
        self.max_rerank = max_rerank
        summaries = np.vstack([e.summary for e in self.dataset])
        self.center = summaries.mean(axis=0)
        self.index = LSHIndex(summaries.shape[1], num_tables, num_hyperplanes, seed)
        self.index.build([e.clip_id for e in self.dataset], summaries - self.center)
        self.last_num_candidates = 0     # for the benchmark

    def query(self, query_features: np.ndarray, query_summary: np.ndarray, k: int = 5) -> list[tuple[DatasetEntry, float]]:
        cand = [self.by_id[i] for i in self.index.candidates(query_summary - self.center)]
        self.last_num_candidates = len(cand)
        if self.max_rerank is not None and len(cand) > self.max_rerank:
            S = np.vstack([e.summary for e in cand])
            d = ((S - query_summary) ** 2).sum(axis=1)
            keep = np.argpartition(d, self.max_rerank)[:self.max_rerank]
            cand = [cand[i] for i in keep]
        scored = ((dtw_distance(query_features, e.features), i) for i, e in enumerate(cand))
        best = heapq.nsmallest(k, scored)
        return [(cand[i], d) for d, i in best]
