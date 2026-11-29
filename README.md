# BirdMatch: matching bird songs with DTW and LSH

Term project for CSE 4081 (Analysis of Algorithms). Team: [names]

Given an unknown bird-song recording, find the most similar recordings in a
labeled collection and guess the species, using two searchers built from
first principles:

- **Brute force + Dynamic Time Warping (DTW):** an O(nm) dynamic program
  between two feature sequences, run against every reference recording:
  O(N·nm) per query.
- **Locality-sensitive hashing (LSH) + DTW rerank:** random-hyperplane LSH
  (L tables × k bits) over a 40-number summary of each recording gives a
  small candidate set, and DTW ranks only those.

The project is also packaged as an assignment for future students: a LaTeX
handout, starter code with stubs and tests, the dataset, and this reference
solution.

## What's here

| Path | What it is |
|---|---|
| `handout/birdmatch_assignment.tex/.pdf` | The assignment description (course template) |
| `handout/proposal.tex/.pdf` | The approved one-page proposal |
| `student_starter/` | What students fill in: `dtw.py`, `search.py`, `benchmark.py`, plus `tests/` (pytest) |
| `blackbox/` | Provided to students: `audio_features.py` (audio → MFCC features), `dataset_loader.py` |
| `solution/` | Reference solution: `dtw.py`, `search.py`, `benchmark.py`, `demo.py`, and `results/` (JSON + figures) |
| `tools/` | Instructor scripts: download from Xeno-canto, compare feature recipes, package the dataset, build the submission zips |
| `birdmatch_dataset.zip` | The dataset (features, splits, metadata, licenses) |
| `dist/` | Built by `tools/make_submission.py`: the student zip and the full submission zip |

## Setup

Python 3.10–3.12 (librosa's dependency numba doesn't support newer versions yet).

```
python3.11 -m venv .venv
source .venv/bin/activate          # fish: source .venv/bin/activate.fish
pip install -r requirements.txt
mkdir -p data/birdmatch_dataset && unzip birdmatch_dataset.zip -d data/birdmatch_dataset
```

## Running it

All commands from the repo root unless noted.

**Tests.** The same tests students get, run against the reference solution:
```
BIRDMATCH_IMPL=solution python -m pytest student_starter/tests      # 26 pass
```

**Demo** (for the presentation). Identifies a held-out recording and prints
the top-3 species guesses from both searchers, with timings:
```
cd solution
python demo.py --random
python demo.py --query-id XC431118
python demo.py --audio ../data/raw_audio_songs/Cuculus_canorus/XC431118.mp3
```

**Benchmark.** Reproduces every number and figure below (about 15 minutes on
12 cores; the 266 × 919 DTW matrix is the slow part and is cached after the
first run):
```
cd solution
OMP_NUM_THREADS=1 python benchmark.py --data ../data/birdmatch_dataset --jobs 10 --only accuracy recall
OMP_NUM_THREADS=1 python benchmark.py --data ../data/birdmatch_dataset --only scaling umap --max-rerank 100
python make_handout_macros.py      # copies the numbers + UMAP figure into the handout
```
`OMP_NUM_THREADS=1` stops numpy from starting extra threads inside each
worker process, which otherwise overloads the machine.

**Handout** (run twice for references):
```
cd handout && pdflatex birdmatch_assignment.tex && pdflatex birdmatch_assignment.tex
```

**Submission zips:**
```
python tools/make_submission.py               # dist/birdmatch_assignment.zip, dist/birdmatch_submission.zip
python tools/make_submission.py --with-audio  # also dist/birdmatch_raw_audio.zip (~2 GB of original recordings)
```

**Rebuilding the dataset from scratch** (optional; needs a Xeno-canto API key
in the `XC_API_KEY` environment variable, never in a file):
```
cd tools
python fetch_xeno_canto.py --species-file species.txt --per-species 60 --type song --clean-only --out ../data/raw_audio_songs
python evaluate_variants.py --raw ../data/raw_audio_songs --jobs 4       # compares feature recipes
python package_dataset.py --raw ../data/raw_audio_songs --variant mfcc --out ../birdmatch_dataset.zip
```

## Data

- **Source:** [Xeno-canto](https://xeno-canto.org), API v3. 20 species, 60
  *song* recordings each (calls excluded, since a species' song and call
  sound nothing alike), with no background species listed. After decoding,
  1,185 usable recordings (black-capped chickadee has 46; one clip was too
  short).
- **Licenses:** each recording keeps its own Creative Commons license (mostly
  BY-NC-SA). No-derivatives licenses were skipped, because we trim and
  resample the audio. `metadata.csv` and `ATTRIBUTION.md` in the dataset zip
  list the recordist, license and link for every recording.
- **Features:** loudest 10 s of each recording → 20 MFCCs (300 Hz–10 kHz)
  every 46 ms (about 200 frames), standardized with reference-set
  statistics only. Summary vector = per-coefficient mean and std (40 numbers).
- **Split:** 919 reference / 266 held-out queries, split *by recordist*, so
  no query is a near-copy of a reference recording by the same person.

## Results (reference solution)

Numbers from `solution/results/results.json`. Chance is 1/20 = 5% for top-1
and 3/20 = 15% for top-3.

**Species accuracy, all 266 held-out queries:**

| | Top-1 | 5-NN vote | Top-3 species | Top-5 species |
|---|---|---|---|---|
| Brute-force DTW | 12.8% | 14.7% | 28.9% | 42.9% |
| LSH (L=8, k=8) + DTW | 19.9% | 21.8% | 36.1% | 51.1% |
| Summary vector, nearest neighbor (no DTW) | 38.7% | 39.8% | 57.5% | 69.9% |

![accuracy](solution/results/fig_accuracy.png)

**LSH recall of the brute-force top 5** (left) and the fraction of the
dataset sent to DTW (right), for L tables × k bits:

![recall](solution/results/fig_recall.png)

**Query time vs N** (left), with brute force measured up to N = 3,000 and
extrapolated beyond, and LSH + DTW measured up to N = 10⁶ (DTW on at most 100
candidates). Right: the LSH candidate set size.

![scaling](solution/results/fig_scaling.png)

| | N = 1,000 | N = 10⁶ |
|---|---|---|
| Brute-force DTW | 9.1 s (measured) | ~2.2 hours (fitted t ∝ N^0.99, extrapolated) |
| LSH + DTW | 0.62 s | 0.94 s (measured) |

**UMAP** of all recordings' summary vectors, one panel per species:

![umap](solution/results/fig_umap.png)

### What the results say

1. **The algorithms scale the way the analysis predicts.** Brute force grows
   as N^0.99, i.e. linearly, as O(N·nm) says. At about 8.4 ms per DTW pair,
   a search of a million-recording archive (roughly Xeno-canto's size) would
   take over two hours per query. LSH + DTW stays under a second up to
   N = 10⁶.
2. **With k fixed, LSH is still O(N), just with a small constant.** The
   candidate set is a steady ~7% of N (the right scaling panel is a straight
   line parallel to "all of N"). The query time stays flat only because DTW
   runs on at most 100 candidates, pre-sorted by summary distance; hashing
   and that sort are cheap vector operations. Keeping |C| constant instead
   would mean growing k like log₂ N.
3. **LSH recall of DTW's own top 5 is low** (27% at L=8, k=8, looking at 7%
   of the data; 84% needs L=16, k=4, which looks at 63%). The summary vector
   (timing thrown away) and DTW (timing aligned) disagree about which
   recordings are "close".
4. **Whole-clip DTW is the weak link for species accuracy.** A plain
   nearest neighbor on the 40-number summary vectors beats brute-force DTW,
   and LSH + DTW beats brute-force DTW because its candidates were already
   filtered by summary similarity. DTW forces two 10-second clips to line up
   start to end, but two birds of the same species rarely start a phrase at
   the same moment or repeat it the same number of times. Subsequence DTW
   (letting one clip match any stretch of the other) is the natural next
   step.
5. **Top-3 guesses:** the right bird is among the three guesses 29% of the
   time with brute-force DTW and 36% with LSH + DTW, against 15% chance.

### Differences from the proposal

- The dataset is 1,185 recordings of 20 species, at the low end of the
  proposal's "20–50 species, a few thousand recordings". The first download
  mixed songs and calls about 50/50, which made matching much harder, so it
  was replaced with songs only.
- The proposal's "top-5 accuracy (species chosen by vote among the nearest
  matches)" is reported two ways: 5-NN vote, and whether the species is among
  the first 5 distinct species. Top-3 species is also reported.
- `IndexedSearcher` centers the summary vectors before hashing (otherwise
  the always-positive std half puts most recordings in the same buckets).
  It also has an optional `max_rerank` cap, used for the N = 10⁶ timing.

## References

Algorithms and data:
- H. Sakoe and S. Chiba, "Dynamic programming algorithm optimization for spoken word recognition," *IEEE Trans. ASSP*, 26(1):43–49, 1978.
- P. Indyk and R. Motwani, "Approximate nearest neighbors: towards removing the curse of dimensionality," *Proc. STOC*, 604–613, 1998.
- M. S. Charikar, "Similarity estimation techniques from rounding algorithms," *Proc. STOC*, 380–388, 2002.
- A. Wang, "An industrial-strength audio search algorithm," *Proc. ISMIR*, 2003.
- J. W. Cooley and J. W. Tukey, "An algorithm for the machine calculation of complex Fourier series," *Math. Comput.*, 19(90):297–301, 1965.
- S. B. Davis and P. Mermelstein, "Comparison of parametric representations for monosyllabic word recognition in continuously spoken sentences," *IEEE Trans. ASSP*, 28(4):357–366, 1980.
- B. McFee et al., "librosa: Audio and music signal analysis in Python," *Proc. SciPy*, 2015.
- L. McInnes, J. Healy, and J. Melville, "UMAP: Uniform manifold approximation and projection for dimension reduction," arXiv:1802.03426, 2018.
- S. Kahl, C. M. Wood, M. Eibl, and H. Klinck, "BirdNET: A deep learning solution for avian diversity monitoring," *Ecol. Inform.*, 61:101236, 2021.
- Xeno-canto Foundation, https://xeno-canto.org (all recordings; per-recording credits in `ATTRIBUTION.md`).
- Inspiration: "Visualizing Bird Songs" by Lucio Arese (YouTube).

Libraries: numpy, librosa and soundfile (feature extraction only, inside
`blackbox/`), matplotlib and umap-learn (figures only), pytest (tests),
scikit-learn (only in `tools/evaluate_variants.py`, for a logistic-regression
ceiling used to choose features; not part of the solution). DTW, LSH and
both searchers use numpy and the Python standard library only.

**AI use:** Anthropic's Claude (on claude.ai and through Claude Code) was
used to plan the project, write and debug code (downloader, feature
pipeline, reference solution, tests, benchmark), and draft the handout and
this README. Every number reported here comes from running the code in this
repository on the downloaded data.
