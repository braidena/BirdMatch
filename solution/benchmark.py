#!/usr/bin/env python3
"""
Reference solution: benchmark (Task 4).

    python benchmark.py --data ../data/birdmatch_dataset --jobs 8

Experiments (each writes JSON + a figure into --out):
  accuracy  species accuracy on the real held-out queries, brute-force DTW
            vs LSH + DTW rerank: top-1, 5-NN vote, top-3 and top-5 species
  recall    LSH recall of the brute-force top-5 as L (tables) and k (bits)
            vary, and the fraction of the dataset each query has to look at
  scaling   query time vs N from 10^2 to 10^6. Past the real reference set,
            entries are synthetic: a real clip's summary vector plus noise,
            sharing that clip's feature sequence (so a DTW on it costs the
            same as on a real clip). Synthetic entries are for speed only;
            they never count toward accuracy.
  umap      2-D UMAP of every clip's summary vector, one panel per species
"""

from __future__ import annotations

import argparse
import collections
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "blackbox"))
sys.path.insert(0, str(HERE))
from dataset_loader import DatasetEntry, load_dataset  # noqa: E402
from dtw import dtw_distance  # noqa: E402
from search import IndexedSearcher, NaiveSearcher  # noqa: E402

# chart tokens (light surface)
SURFACE, INK, INK2, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9"
BLUE, ORANGE = "#2a78d6", "#eb6834"


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

_REF = None


def _init(ref):
    global _REF
    _REF = ref


def _dtw_row(q):
    return [dtw_distance(q, r) for r in _REF]


def dtw_matrix(queries, reference, jobs):
    """D[i, j] = DTW(query i, reference j), computed in parallel."""
    with Pool(jobs, initializer=_init, initargs=([r.features for r in reference],)) as p:
        return np.array(p.map(_dtw_row, [q.features for q in queries], chunksize=1))


def ranked_species(dist_row, ref_lab):
    """Distinct species in order of their closest finite-distance match."""
    out = []
    for j in np.argsort(dist_row):
        if not np.isfinite(dist_row[j]):
            break
        if ref_lab[j] not in out:
            out.append(ref_lab[j])
    return out


def species_metrics(D, qlab, ref_lab):
    """Accuracy numbers from a (queries x reference) distance matrix.
    inf = "not a candidate" (LSH), so those entries are never guessed."""
    top1 = vote5 = top3 = top5 = 0
    for i in range(len(qlab)):
        order = [j for j in np.argsort(D[i])[:5] if np.isfinite(D[i, j])]
        if order:
            top1 += ref_lab[order[0]] == qlab[i]
            # ties go to the species with the nearer match (Counter keeps insertion order)
            vote5 += collections.Counter(ref_lab[order]).most_common(1)[0][0] == qlab[i]
        guesses = ranked_species(D[i], ref_lab)
        top3 += qlab[i] in guesses[:3]
        top5 += qlab[i] in guesses[:5]
    n = len(qlab)
    return {"top1": top1 / n, "vote5": vote5 / n, "top3_species": top3 / n, "top5_species": top5 / n}


def candidate_ids(searcher, queries):
    return [searcher.index.candidates(q.summary - searcher.center) for q in queries]


def style(ax):
    ax.set_facecolor(SURFACE)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(MUTED)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def fig(*a, **kw):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    f, ax = plt.subplots(*a, **kw)
    f.patch.set_facecolor(SURFACE)
    return f, ax


# ---------------------------------------------------------------------------
# experiments
# ---------------------------------------------------------------------------

def run_accuracy(reference, queries, D, args):
    ref_lab = np.array([r.label for r in reference])
    qlab = np.array([q.label for q in queries])
    brute = species_metrics(D, qlab, ref_lab)

    searcher = IndexedSearcher(reference, args.L, args.k, max_rerank=args.max_rerank)
    pos = {r.clip_id: j for j, r in enumerate(reference)}
    cands = candidate_ids(searcher, queries)
    # LSH + full DTW rerank returns exactly the DTW-nearest among the candidates,
    # so its accuracy can be read off D with non-candidates masked out
    DL = np.full_like(D, np.inf)
    for i, c in enumerate(cands):
        idx = [pos[x] for x in c]
        DL[i, idx] = D[i, idx]
    lsh = species_metrics(DL, qlab, ref_lab)

    # sanity check: the real IndexedSearcher agrees with the masked matrix
    for i in range(min(3, len(queries))):
        got = [e.clip_id for e, _ in searcher.query(queries[i].features, queries[i].summary, k=5)]
        want = [reference[j].clip_id for j in np.argsort(DL[i])[:5] if np.isfinite(DL[i, j])]
        if args.max_rerank is None or len(cands[i]) <= args.max_rerank:
            assert got == want, (got, want)

    # summary-vector 1-NN (no DTW at all), for context
    Sr = np.vstack([r.summary for r in reference])
    Sq = np.vstack([q.summary for q in queries])
    DS = ((Sq[:, None, :] - Sr[None, :, :]) ** 2).sum(-1)
    summ = species_metrics(DS, qlab, ref_lab)

    n_species = len(set(ref_lab))
    res = {"n_queries": len(queries), "n_reference": len(reference), "n_species": n_species,
           "chance": {"top1": 1 / n_species, "vote5": 1 / n_species,
                      "top3_species": 3 / n_species, "top5_species": 5 / n_species},
           "L": args.L, "k": args.k,
           "mean_candidates": float(np.mean([len(c) for c in cands])),
           "brute_dtw": brute, "lsh_dtw": lsh, "summary_1nn": summ}

    metrics = ["top1", "vote5", "top3_species", "top5_species"]
    names = ["Top-1", "5-NN vote", "Top-3 species", "Top-5 species"]
    f, ax = fig(figsize=(7, 3.4))
    style(ax)
    x = np.arange(len(metrics))
    w = 0.36
    for off, key, color, label in ((-w / 2, "brute_dtw", BLUE, "Brute-force DTW"),
                                   (w / 2, "lsh_dtw", ORANGE, f"LSH (L={args.L}, k={args.k}) + DTW")):
        vals = [res[key][m] for m in metrics]
        ax.bar(x + off, vals, w - 0.03, color=color, label=label, zorder=2)
        for xi, v in zip(x + off, vals):
            ax.text(xi, v + 0.01, f"{v:.0%}", ha="center", va="bottom", fontsize=8, color=INK2)
    for xi, m in zip(x, metrics):
        ax.plot([xi - w, xi + w], [res["chance"][m]] * 2, color=INK, linestyle=(0, (2, 2)), linewidth=1.2, zorder=3)
    ax.plot([], [], color=INK, linestyle=(0, (2, 2)), linewidth=1.2, label="Chance")
    ax.set_xticks(x, names)
    ax.set_ylim(0, 1)
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    ax.set_ylabel("Queries answered correctly", color=INK2, fontsize=9)
    ax.legend(frameon=False, fontsize=8, loc="upper left", labelcolor=INK2)
    ax.set_title(f"Species accuracy on {len(queries)} held-out recordings", color=INK, fontsize=11, loc="left")
    f.tight_layout()
    f.savefig(args.out / "fig_accuracy.png", dpi=200)
    return res


def run_recall(reference, queries, D, args):
    top5 = [set(reference[j].clip_id for j in np.argsort(D[i])[:5]) for i in range(len(queries))]
    Ls, ks = [1, 2, 4, 8, 16], [4, 6, 8, 10, 12, 14, 16]
    recall = np.zeros((len(Ls), len(ks)))
    frac = np.zeros_like(recall)
    for a, L in enumerate(Ls):
        for b, k in enumerate(ks):
            s = IndexedSearcher(reference, L, k)
            cands = candidate_ids(s, queries)
            recall[a, b] = np.mean([len(c & t) / 5 for c, t in zip(cands, top5)])
            frac[a, b] = np.mean([len(c) for c in cands]) / len(reference)

    f, axes = fig(1, 2, figsize=(9, 3.4))
    for ax, M, title, fmt in ((axes[0], recall, "Recall of the brute-force top 5", "{:.2f}"),
                              (axes[1], frac, "Fraction of dataset sent to DTW", "{:.3f}")):
        ax.imshow(M, cmap="Blues", vmin=0, vmax=1, aspect="auto")
        for a in range(len(Ls)):
            for b in range(len(ks)):
                ax.text(b, a, fmt.format(M[a, b]), ha="center", va="center", fontsize=8,
                        color="white" if M[a, b] > 0.55 else INK)
        ax.set_xticks(range(len(ks)), ks)
        ax.set_yticks(range(len(Ls)), Ls)
        ax.set_xlabel("k (bits per table)", color=INK2, fontsize=9)
        ax.set_ylabel("L (tables)", color=INK2, fontsize=9)
        ax.tick_params(colors=INK2, labelsize=9, length=0)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.set_title(title, color=INK, fontsize=11, loc="left")
    f.tight_layout()
    f.savefig(args.out / "fig_recall.png", dpi=200)
    return {"L": Ls, "k": ks, "recall_at_5": recall.round(3).tolist(), "candidate_fraction": frac.round(4).tolist()}


def synthetic_reference(reference, n, noise, rng):
    """First n real clips if n <= len(reference); otherwise all real clips plus
    n - len(reference) noisy copies of random real clips' summary vectors."""
    if n <= len(reference):
        return [reference[i] for i in rng.choice(len(reference), n, replace=False)]
    S = np.vstack([r.summary for r in reference])
    sigma = S.std(axis=0)
    extra = n - len(reference)
    parents = rng.integers(len(reference), size=extra)
    Syn = S[parents] + rng.standard_normal((extra, S.shape[1])) * sigma * noise
    return list(reference) + [DatasetEntry(f"syn{i}", "synthetic", reference[p].features, Syn[i])
                              for i, p in enumerate(parents.tolist())]


def power_fit(N, t):
    """Least-squares fit of log t = log a + b log N. Returns (a, b)."""
    b, loga = np.polyfit(np.log(N), np.log(t), 1)
    return float(np.exp(loga)), float(b)


def run_scaling(reference, queries, args):
    rng = np.random.default_rng(args.seed)
    Ns = [n for n in (100, 300, 1_000, 3_000, 10_000, 30_000, 100_000, 300_000, 1_000_000) if n <= args.scale_max]
    qs = [queries[i] for i in rng.choice(len(queries), args.scale_queries, replace=False)]
    rows = []
    for n in Ns:
        entries = synthetic_reference(reference, n, args.noise, rng)
        row = {"N": n}
        if n <= args.brute_max:
            s = NaiveSearcher(entries)
            t0 = time.perf_counter()
            for q in qs[:args.brute_queries]:
                s.query(q.features, k=5)
            row["brute_s"] = (time.perf_counter() - t0) / args.brute_queries
        t0 = time.perf_counter()
        s = IndexedSearcher(entries, args.L, args.k, max_rerank=args.max_rerank)
        row["lsh_build_s"] = time.perf_counter() - t0
        sizes = []
        t0 = time.perf_counter()
        for q in qs:
            s.query(q.features, q.summary, k=5)
            sizes.append(s.last_num_candidates)
        row["lsh_s"] = (time.perf_counter() - t0) / len(qs)
        row["mean_candidates"] = float(np.mean(sizes))
        rows.append(row)
        print(f"   N={n:>9,}  " + "  ".join(f"{k}={v:.4g}" for k, v in row.items() if k != "N"), flush=True)
        del entries, s

    bN = np.array([r["N"] for r in rows if "brute_s" in r], float)
    bt = np.array([r["brute_s"] for r in rows if "brute_s" in r])
    ba, bb = power_fit(bN, bt)
    lN = np.array([r["N"] for r in rows], float)
    lt = np.array([r["lsh_s"] for r in rows])
    la, lb = power_fit(lN[lN >= 1_000], lt[lN >= 1_000])
    ms_pair = 1000 * float(np.mean(bt / bN))
    for r in rows:
        r["brute_fit_s"] = ba * r["N"] ** bb
        r["lsh_no_cap_est_s"] = r["mean_candidates"] * ms_pair / 1000
    big = 1_000_000
    res = {"rows": rows, "brute_fit": {"a": ba, "b": bb}, "lsh_fit_N_ge_1000": {"a": la, "b": lb},
           "ms_per_dtw_pair": ms_pair, "L": args.L, "k": args.k, "max_rerank": args.max_rerank,
           "noise": args.noise, "n_queries": len(qs), "brute_queries": args.brute_queries,
           "extrapolated_1e6": {"brute_s": ba * big ** bb,
                                "lsh_s": next((r["lsh_s"] for r in rows if r["N"] == big), la * big ** lb)}}

    f, axes = fig(1, 2, figsize=(9, 3.6))
    ax = axes[0]
    style(ax)
    grid = np.logspace(2, 6, 50)
    ax.plot(grid, ba * grid ** bb, color=BLUE, linewidth=2, linestyle=(0, (4, 3)),
            label=f"Brute force, fitted ~N^{bb:.2f} (dashed = extrapolated)")
    ax.plot(bN, bt, "o", color=BLUE, markersize=7, markeredgecolor=SURFACE, markeredgewidth=2, zorder=3,
            label="Brute force, measured")
    ax.plot(lN, lt, "-o", color=ORANGE, linewidth=2, markersize=7, markeredgecolor=SURFACE,
            markeredgewidth=2, label=f"LSH + DTW, measured (L={args.L}, k={args.k}, rerank<={args.max_rerank})")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Reference set size N", color=INK2, fontsize=9)
    ax.set_ylabel("Seconds per query", color=INK2, fontsize=9)
    ax.set_title("Query time", color=INK, fontsize=11, loc="left")
    ax.legend(frameon=False, fontsize=7, labelcolor=INK2, loc="upper left")
    ax = axes[1]
    style(ax)
    ax.plot(lN, [r["mean_candidates"] for r in rows], "-o", color=ORANGE, linewidth=2, markersize=7,
            markeredgecolor=SURFACE, markeredgewidth=2)
    ax.plot(grid, grid, color=MUTED, linewidth=1, linestyle=(0, (2, 2)))
    ax.text(3e5, 3e5 * 1.6, "all of N", color=MUTED, fontsize=8, ha="center")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Reference set size N", color=INK2, fontsize=9)
    ax.set_ylabel("Mean LSH candidates |C|", color=INK2, fontsize=9)
    ax.set_title("Candidate set size", color=INK, fontsize=11, loc="left")
    f.tight_layout()
    f.savefig(args.out / "fig_scaling.png", dpi=200)
    return res


def run_umap(reference, queries, args):
    import umap  # visualization only
    entries = list(reference) + list(queries)
    X = np.vstack([e.summary for e in entries])
    X = (X - X.mean(0)) / (X.std(0) + 1e-8)
    Y = umap.UMAP(n_components=2, n_neighbors=15, min_dist=0.1, random_state=args.seed).fit_transform(X)
    labels = np.array([e.label for e in entries])
    species = sorted(set(labels))
    cols = 5
    rows = (len(species) + cols - 1) // cols
    f, axes = fig(rows, cols, figsize=(11, 2.3 * rows))
    for ax, sp in zip(axes.flat, species):
        m = labels == sp
        ax.scatter(Y[~m, 0], Y[~m, 1], s=3, color=GRID, linewidths=0)
        ax.scatter(Y[m, 0], Y[m, 1], s=8, color=BLUE, linewidths=0)
        ax.set_title(sp.replace("_", " "), fontsize=8, color=INK, style="italic")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_facecolor(SURFACE)
        for s in ax.spines.values():
            s.set_color(GRID)
    for ax in list(axes.flat)[len(species):]:
        ax.axis("off")
    f.suptitle("UMAP of all clips' summary vectors; each panel highlights one species",
               color=INK, fontsize=11, x=0.01, ha="left")
    f.tight_layout()
    f.savefig(args.out / "fig_umap.png", dpi=200)
    np.savez(args.out / "umap_2d.npz", xy=Y, labels=labels, ids=np.array([e.clip_id for e in entries]))
    return {"n_points": len(entries)}


# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="../data/birdmatch_dataset", help="unzipped dataset folder")
    ap.add_argument("--out", default="results")
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--L", type=int, default=8, help="LSH tables")
    ap.add_argument("--k", type=int, default=8, help="LSH bits per table")
    ap.add_argument("--max-rerank", type=int, default=None,
                    help="cap on DTW reranks per query (default: rerank every candidate)")
    ap.add_argument("--only", nargs="+", choices=["accuracy", "recall", "scaling", "umap"],
                    default=["accuracy", "recall", "scaling", "umap"])
    ap.add_argument("--scale-max", type=int, default=1_000_000)
    ap.add_argument("--scale-queries", type=int, default=10, help="queries timed per N for LSH")
    ap.add_argument("--brute-max", type=int, default=3_000, help="largest N timed for brute force")
    ap.add_argument("--brute-queries", type=int, default=2, help="queries timed per N for brute force")
    ap.add_argument("--noise", type=float, default=0.25, help="synthetic noise, in units of per-dim std")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    args.out = Path(args.out)
    args.out.mkdir(parents=True, exist_ok=True)

    reference, queries = load_dataset(args.data)
    print(f"{len(reference)} reference clips, {len(queries)} queries")
    results_path = args.out / "results.json"
    results = json.loads(results_path.read_text()) if results_path.exists() else {}

    D = None
    if {"accuracy", "recall"} & set(args.only):
        cache = args.out / "dtw_query_ref.npz"
        qids, rids = [q.clip_id for q in queries], [r.clip_id for r in reference]
        if cache.exists() and np.load(cache)["qids"].tolist() == qids and np.load(cache)["rids"].tolist() == rids:
            D = np.load(cache)["D"]
            print("loaded cached query x reference DTW matrix")
        else:
            print(f"computing {len(queries)} x {len(reference)} DTW matrix with {args.jobs} processes ...", flush=True)
            t0 = time.time()
            D = dtw_matrix(queries, reference, args.jobs)
            print(f"   done in {time.time() - t0:.0f} s")
            np.savez_compressed(cache, D=D, qids=np.array(qids), rids=np.array(rids))

    for name, fn in (("accuracy", lambda: run_accuracy(reference, queries, D, args)),
                     ("recall", lambda: run_recall(reference, queries, D, args)),
                     ("scaling", lambda: run_scaling(reference, queries, args)),
                     ("umap", lambda: run_umap(reference, queries, args))):
        if name in args.only:
            print(f"\n== {name} ==", flush=True)
            results[name] = fn()
            results_path.write_text(json.dumps(results, indent=2))
            if name == "accuracy":
                for key in ("brute_dtw", "lsh_dtw", "summary_1nn"):
                    print(f"   {key:<12}" + "  ".join(f"{m} {v:.3f}" for m, v in results[name][key].items()))
                print(f"   mean LSH candidates {results[name]['mean_candidates']:.1f}")
    print(f"\nsaved {results_path} and figures in {args.out}/")


if __name__ == "__main__":
    main()
