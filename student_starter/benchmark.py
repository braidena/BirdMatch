#!/usr/bin/env python3
"""
benchmark.py -- TASK 4
=======================
Measure what you built in Tasks 1-3. Run from this folder:

    python benchmark.py --data dataset

Fill in the four TODO functions. Everything else (loading, the synthetic
dataset generator, timing helpers, the plots) is provided. Put the numbers
and figures this script produces into your report.

Speed: one brute-force query is ~900 DTW calls (several seconds). Start
with --queries 20 while debugging; use --queries 50 or more for the report.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from dataset_loader import DatasetEntry, load_dataset
from search import IndexedSearcher, LSHIndex, NaiveSearcher  # noqa: F401


# ---------------------------------------------------------------------------
# PROVIDED helpers
# ---------------------------------------------------------------------------

def synthetic_reference(reference, n, noise=0.25, seed=0):
    """
    A reference set of size n for the scaling experiment.

    n <= len(reference): a random subset of the real clips.
    n >  len(reference): all real clips, plus n - len(reference) synthetic
    entries. Each synthetic entry copies a random real clip's feature
    sequence (so DTW against it costs the same) and adds Gaussian noise to
    its summary vector (noise = fraction of each dimension's std). Synthetic
    entries have label "synthetic": use them for SPEED only, never accuracy.
    """
    rng = np.random.default_rng(seed)
    if n <= len(reference):
        return [reference[i] for i in rng.choice(len(reference), n, replace=False)]
    S = np.vstack([r.summary for r in reference])
    sigma = S.std(axis=0)
    extra = n - len(reference)
    parents = rng.integers(len(reference), size=extra)
    Syn = S[parents] + rng.standard_normal((extra, S.shape[1])) * sigma * noise
    return list(reference) + [DatasetEntry(f"syn{i}", "synthetic", reference[p].features, Syn[i])
                              for i, p in enumerate(parents.tolist())]


def seconds_per_query(run_one_query, queries):
    """Average wall-clock seconds of run_one_query(q) over the queries."""
    t0 = time.perf_counter()
    for q in queries:
        run_one_query(q)
    return (time.perf_counter() - t0) / len(queries)


def ranked_species(results):
    """Distinct species from a list of (entry, distance) results, best first."""
    out = []
    for entry, _ in results:
        if entry.label not in out:
            out.append(entry.label)
    return out


# ---------------------------------------------------------------------------
# TASK 4: your measurements
# ---------------------------------------------------------------------------

def species_accuracy(search_fn, queries, k=10):
    """
    search_fn(q) returns a ranked list of (DatasetEntry, distance) for query
    q (call your searcher with k=k inside it). Return a dict with the
    fraction of queries for which:

        "top1"         the closest match has the query's species
        "vote5"        the most common species among the 5 closest matches
                       is right (break ties in favor of the nearer match)
        "top3_species" the query's species is among the first 3 DISTINCT
                       species in the ranking (see ranked_species)
        "top5_species" same, first 5 distinct species
    """
    # TODO: implement me
    raise NotImplementedError


def lsh_recall(reference, queries, num_tables, num_hyperplanes, k=5):
    """
    Recall of the brute-force top-k: for each query, what fraction of its
    true k nearest neighbors by DTW (NaiveSearcher) end up in the LSH
    candidate set? Also return the mean candidate-set size as a fraction of
    len(reference). Returns (mean_recall, mean_candidate_fraction).

    Tip: the brute-force top-k does not depend on (L, k), so compute it once
    per query and reuse it across all the settings you try.
    """
    # TODO: implement me
    raise NotImplementedError


def time_vs_n(reference, queries, sizes, brute_max=3000, **lsh_params):
    """
    For each N in sizes: build synthetic_reference(reference, N), then time
    a query with NaiveSearcher (only for N <= brute_max; it is too slow
    beyond that) and with IndexedSearcher(**lsh_params). Also record the
    mean number of LSH candidates. Return a list of dicts, one per N, e.g.
    {"N": 1000, "brute_s": 5.1, "lsh_s": 0.4, "mean_candidates": 63.0}.
    """
    # TODO: implement me
    raise NotImplementedError


def fit_growth(N, seconds):
    """
    Fit seconds = a * N^b by least squares on log(seconds) vs log(N).
    Return (a, b). Use it to extrapolate brute force to N = 10^6, and
    compare b for the two methods with the Big-O you derived.
    """
    # TODO: implement me
    raise NotImplementedError


# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="dataset")
    ap.add_argument("--queries", type=int, default=20)
    ap.add_argument("--L", type=int, default=8)
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--scale-max", type=int, default=1_000_000)
    args = ap.parse_args()

    reference, queries = load_dataset(args.data)
    rng = np.random.default_rng(0)
    qs = [queries[i] for i in rng.choice(len(queries), min(args.queries, len(queries)), replace=False)]
    print(f"{len(reference)} reference clips, using {len(qs)} of {len(queries)} queries")
    out = {}

    naive = NaiveSearcher(reference)
    indexed = IndexedSearcher(reference, args.L, args.k)
    out["accuracy_brute"] = species_accuracy(lambda q: naive.query(q.features, k=10), qs)
    out["accuracy_lsh"] = species_accuracy(lambda q: indexed.query(q.features, q.summary, k=10), qs)
    print("accuracy", out["accuracy_brute"], out["accuracy_lsh"])

    out["recall"] = [{"L": L, "k": k, "recall_fraction": lsh_recall(reference, qs, L, k)}
                     for L in (1, 2, 4, 8, 16) for k in (4, 8, 12, 16)]
    print("recall", out["recall"])

    sizes = [n for n in (100, 300, 1_000, 3_000, 10_000, 100_000, 1_000_000) if n <= args.scale_max]
    rows = time_vs_n(reference, qs[:5], sizes, num_tables=args.L, num_hyperplanes=args.k, max_rerank=100)
    out["scaling"] = rows
    bN = [r["N"] for r in rows if "brute_s" in r]
    a, b = fit_growth(np.array(bN, float), np.array([r["brute_s"] for r in rows if "brute_s" in r]))
    out["brute_fit"] = {"a": a, "b": b, "extrapolated_1e6_s": a * 1e6 ** b}
    print("scaling", rows, out["brute_fit"])

    Path("results.json").write_text(json.dumps(out, indent=2))
    print("saved results.json")


if __name__ == "__main__":
    main()
