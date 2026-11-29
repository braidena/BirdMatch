#!/usr/bin/env python3
"""
demo.py -- identify an unknown bird song (for the presentation).

    python demo.py --random                        a random held-out query
    python demo.py --query-id XC123456             a specific held-out query
    python demo.py --audio some_song.mp3           any recording

Prints the top-3 species guesses from brute-force DTW and from LSH + DTW,
with timings. Held-out queries are never in the reference set, so they are
fair "unknown" songs; their audio is in data/raw_audio_songs/ if you want
to play it first.
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "blackbox"))
sys.path.insert(0, str(HERE))
from dataset_loader import load_dataset  # noqa: E402
from search import IndexedSearcher, NaiveSearcher  # noqa: E402


def show(title, results, seconds, n_compared):
    guesses = []
    for entry, d in results:
        if entry.label not in [g for g, _ in guesses]:
            guesses.append((entry.label, d))
    print(f"\n{title}: {seconds:.2f} s, {n_compared} DTW comparisons")
    for rank, (label, d) in enumerate(guesses[:3], 1):
        print(f"   {rank}. {label.replace('_', ' '):<26} (DTW distance {d:,.0f})")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--random", action="store_true")
    g.add_argument("--query-id")
    g.add_argument("--audio")
    ap.add_argument("--data", default="../data/birdmatch_dataset")
    ap.add_argument("--raw", default="../data/raw_audio_songs")
    ap.add_argument("--L", type=int, default=8)
    ap.add_argument("--k", type=int, default=8)
    args = ap.parse_args()

    reference, queries = load_dataset(args.data)
    if args.audio:
        from audio_features import summarize_features, variant_clip_features
        z = np.load(Path(args.data) / "feature_stats.npz")
        feats = variant_clip_features(args.audio, "mfcc", (z["mean"], z["std"]))
        summary = summarize_features(feats.astype(np.float64))
        truth, where = None, args.audio
    else:
        q = np.random.default_rng().choice(queries) if args.random else \
            next(x for x in queries if x.clip_id == args.query_id)
        feats, summary, truth = q.features, q.summary, q.label
        with open(Path(args.data) / "metadata.csv", newline="", encoding="utf-8") as f:
            paths = {f"XC{r['id']}": r["path"] for r in csv.DictReader(f)}
        where = Path(args.raw) / paths.get(q.clip_id, "?")
        print(f"query {q.clip_id}  (audio: {where})")

    print(f"searching {len(reference)} reference recordings of {len({r.label for r in reference})} species")
    t0 = time.perf_counter()
    brute = NaiveSearcher(reference).query(feats, k=20)
    show("Brute-force DTW", brute, time.perf_counter() - t0, len(reference))

    s = IndexedSearcher(reference, args.L, args.k)
    t0 = time.perf_counter()
    lsh = s.query(feats, summary, k=20)
    show(f"LSH (L={args.L}, k={args.k}) + DTW", lsh, time.perf_counter() - t0, s.last_num_candidates)

    if truth:
        print(f"\nTrue species: {truth.replace('_', ' ')}")


if __name__ == "__main__":
    main()
