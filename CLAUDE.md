# BirdMatch — project notes for Claude Code

This file carries over the context from a long claude.ai conversation where the
project was planned and started. Read it fully before doing anything.

## What this project is

A course project for an **intro Analysis of Algorithms** class (Python). The
student loves birds; a YouTube video ("Visualizing Bird Songs" by Lucio Arese,
3D point clouds built from bird-song spectrograms) got them curious about
(1) how a computer matches an unknown bird song to a species, and (2) how to
*see* which songs sound alike.

The project does two things:

1. **Builds a bird-song matcher**: take an unknown recording, find its closest
   matches in a labeled collection, measure speed and accuracy, and draw the
   whole collection as a 3D map (UMAP) colored by species.
2. **Packages it as an assignment** for other students: a LaTeX handout,
   starter code with stubs and tests, the dataset zip, and a complete reference
   solution. The signal processing (FFT/STFT, mel/MFCC/PCEN features) is a
   provided "black box"; the **algorithms are the student's job**.

### Algorithms (the graded content)
- **DTW** (Dynamic Time Warping): dynamic program, O(nm), aligns two
  variable-length feature sequences. Students implement it.
- **Brute-force search**: DTW against every reference clip. Baseline.
- **LSH + DTW rerank**: random-hyperplane LSH (SimHash; k bits per table, L
  tables) over a fixed-length summary vector per clip (per-dimension mean and
  std over frames) gives a small candidate set; DTW ranks only those
  candidates. Classic "cheap filter, expensive rerank".
- **Benchmark**: query time vs N (10^2 up to 10^6) for both methods; LSH
  recall of the brute-force top-k as L and k vary; species accuracy.
- **3D UMAP map** of clips colored by species (now a main goal, not optional).
  UMAP on a precomputed DTW distance matrix, or on the summary vectors.

Why DTW and LSH both: DTW is a *distance* between two clips (accurate, slow);
LSH is an *index* that avoids comparing against everything (fast,
approximate). Why not deep learning (BirdNET etc.): this is an algorithms
course; DP and hashing are analyzable in Big-O, a CNN isn't. Say that in the
handout.

**Grade the algorithms, not species accuracy**: correctness of DTW, LSH recall
vs brute force, and how the speedup grows with N. Species accuracy is reported
honestly and discussed, because it depends on the features and the data, not
on the student's algorithm.

## Folder layout

```
birdmatch/
  CLAUDE.md                 this file
  requirements.txt          numpy scipy librosa soundfile matplotlib (+ scikit-learn, umap-learn later)
  blackbox/                 PROVIDED to students
    audio_features.py       load audio, features, summarize_features, variants, standardizer
    dataset_loader.py       load_dataset(root) -> (reference, queries) of DatasetEntry
  tools/                    instructor-side scripts (not given to students)
    fetch_xeno_canto.py     downloader for the Xeno-canto API v3
    species.txt             species list (20 species)
    evaluate_variants.py    compares feature recipes on the downloaded audio
    package_dataset.py      builds birdmatch_dataset.zip from downloaded audio
  solution/                 reference solution (grows into the answer key)
    dtw.py                  DONE: dtw_distance, dtw_distance_banded (verified vs librosa)
  student_starter/          stubs handed to students
    dtw.py                  stub with full spec + docstrings
    search.py               stubs: NaiveSearcher, LSHIndex, IndexedSearcher
  handout/
    proposal.tex / .pdf     one-page proposal (casual tone, mostly "why")
  data/                     NOT in git / not in any zip
    raw_audio_songs/        the songs-only download (see below)
```

## Data

- Source: **Xeno-canto API v3** (`https://xeno-canto.org/api/3/recordings`),
  tagged queries only, needs a personal API key.
- The key lives ONLY in the environment variable `XC_API_KEY`. Never write it
  into a file, the metadata, a zip, or git.
- Each recording has its own Creative Commons license. The downloader skips
  NoDerivatives (`-nd`) licenses by default because we trim/resample audio.
  `package_dataset.py` writes `ATTRIBUTION.md` + `metadata.csv` (recordist,
  license, url) into the zip; keep them with any redistribution.
- Restricted species come back redacted and are skipped; recordings whose
  identification status isn't "identified" are skipped.

### History (why the data looks the way it does)

1. **First download** (`data/raw_audio`, 1,200 recordings, 20 species, 60
   each): songs and calls mixed ~50/50 for most species. Raven and blue jay
   were almost all calls. A species' song and its call sound completely
   different, so this made matching much harder.
2. Results on that first dataset (held-out queries, split by recordist;
   chance = 5%):

   | variant      | summary 1-NN (256 q) | DTW 1-NN (40 q) | DTW 5-NN vote |
   |--------------|----------------------|-----------------|---------------|
   | mfcc         | 0.208                | 0.150           | 0.075         |
   | mfcc_cmn     | 0.224                | 0.050           | 0.025         |
   | pcen         | 0.236                | 0.225           | 0.225         |
   | logmel_floor | 0.240                | 0.200           | 0.175         |

   The DTW column has about ±12 points of sampling error (40 queries). The
   original per-clip z-scored MFCC pipeline (`clip_features`, now "LEGACY")
   scored 13% DTW / 17.6% summary.
3. The student listened to the mp3s: **background noise is minimal**, the bird
   is clearly audible. So noise was NOT the main problem. Diagnosis: the
   song/call mix, plus a 1 kHz lower band edge that cut out low-voiced birds
   (owl, cuckoo).
4. **Re-download (current)**: songs only, no recordings that list background
   species, into a new folder:
   ```
   python fetch_xeno_canto.py --species-file species.txt --per-species 60 --type song --clean-only --out ../data/raw_audio_songs
   ```
   `species.txt` swapped Corvus corax and Cyanocitta cristata (almost no
   songs) for Turdus philomelos and Alauda arvensis.

### Feature pipeline (blackbox/audio_features.py)
- Each recording -> its loudest 10 s (`loudest_window`) -> features -> average
  every 4 frames (`pool_frames`) -> ~200 frames per clip, ~46 ms per frame.
- Band: **300 Hz – 10 kHz** (`FMIN, FMAX`). Was 1 kHz; lowered for owls,
  cuckoos etc. The 300 Hz change has only been syntax-checked, not run.
- Variants (`VARIANTS`): `mfcc`, `mfcc_cmn`, `pcen`, `logmel_floor`,
  `pcen_a50`, `pcen_a30` (the last two keep only the loudest 50%/30% of
  frames, also making DTW 2–3x cheaper).
- No per-clip normalization. Features are standardized ONCE with statistics
  from the **reference set only** (`fit_standardizer`), saved as
  `feature_stats.npz` so a new query clip can be processed the same way with
  `variant_clip_features(path, variant, stats)`.
- Clips shorter than 20 frames after pooling are dropped.
- Held-out queries (~20%) are split **by recordist**: all of one recordist's
  clips for a species go to the same side, so near-duplicate takes can't leak.

### Speed
- Pure-Python DTW with the cost matrix precomputed (`scipy cdist`) then a
  list-based DP loop: ~5–6 ms per pair at ~200x200 frames. One brute-force
  query vs ~950 reference clips ≈ 5 s.
- A naive student DTW calling `np.linalg.norm` inside the double loop is ~18x
  slower (~110 ms/pair). The handout must tell students to precompute the
  cost matrix. Have them evaluate accuracy on ~50 queries, not all.

## STATUS (2026-11-26): project complete; see README.md

- Approved proposal (handout/proposal.tex) is binding: 20-dim MFCC features
  (variant `mfcc`, 40-dim summaries), 2-D UMAP, top-1/top-5, recall vs L,k,
  time vs N 10^2..10^6 with extrapolation. Don't edit the proposal.
- Course guidelines: "Term Project.pdf" (first-principles algorithms, README
  with run steps + references incl. AI use, all data, starter code, full
  assignment description). Handout uses the course template from
  "Homework Latex Template.tar.gz" (course code CSE 4081 taken from it; the
  guidelines PDF says CSE 4083 -- unresolved, ask the student).
- Songs-only eval (tools/variant_results_songs.json): all variants ~32-39%
  summary 1-NN, 11-18% DTW 1-NN; pcen_a30 was best but mfcc kept per proposal.
- Dataset packaged with mfcc: 919 reference / 266 queries. Reference
  results in solution/results/ (benchmark.py). Headline: LSH(L=8,k=8)+DTW
  beats brute DTW on species accuracy (36% vs 29% top-3); summary 1-NN beats
  both (58%). Whole-clip DTW is the weak link; subsequence DTW is the
  natural next step (not done).
- Handout numbers come from handout/results_macros.tex, generated by
  solution/make_handout_macros.py -- never type numbers in by hand.
- Run benchmarks with OMP_NUM_THREADS=1 (numpy threads oversubscribe the
  worker pool otherwise). Use the .venv (Python 3.11; librosa/numba need <=3.12).
- Open items: team names ("[names]" in README, [Your Name] in proposal),
  presentation slides, whether to ship the ~2 GB raw audio
  (`tools/make_submission.py --with-audio`).

## Things to keep in mind
- The proposal's references were written from memory and are **unverified**;
  check them before submission.
- Compile LaTeX with `pdflatex` (twice) and check it stays one page.
- Don't put raw audio in the student zip unless asked (`--include-audio`
  exists); licensing for redistribution should be checked with the instructor.
- Keep explanations plain; the student prefers a casual tone in writeups.
