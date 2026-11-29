# BirdMatch — presentation plan

Target: **~13 minutes of talking + ~2 minutes for questions** (hard cap 15).
About 13 slides, so roughly a minute each. Times below add up to 13:00.

Every number here comes from `solution/results/results.json` (same numbers as
the README and the handout macros). If the benchmark gets re-run, re-check
them before presenting.

---

## Slide 1 — Title (0:20)

- **BirdMatch: matching bird songs with DTW and LSH**
- Names, CSE 4081 (double-check: the guidelines PDF says 4083), date
- Background image: the UMAP figure (`solution/results/fig_umap.png`) faded out

**Say:** one line: "We built a program that hears an unknown bird song and
guesses the species, and we measured how fast and how well it does it."

---

## Slide 2 — Where the idea came from (1:00)

- My mom loves birds → I got into birds too
- The video: **"Visualizing Bird Songs" by Lucio Arese** — songs turned into
  3D point clouds from their spectrograms
- Two questions it left me with:
  1. How does a computer match an unknown song to a species?
  2. Can you *see* which songs sound alike?

**Show:** a 10–15 s clip of the video (have it downloaded locally, don't rely
on Wi-Fi). Keep it short; this is the hook, not the content.

---

## Slide 3 — How other people do it (0:50)

- **Merlin / BirdNET** (Cornell): deep learning (CNNs on spectrograms),
  trained on huge datasets, very accurate
- **Shazam** (Wang 2003): audio fingerprints + hashing to search millions of
  songs fast
- Why we didn't use deep learning: this is an *algorithms* class. A dynamic
  program and a hash table can be analyzed in Big-O; a neural net can't, really.
- So we borrowed the *Shazam idea* (hash to avoid comparing against
  everything) and paired it with a classic distance (DTW)

---

## Slide 4 — The data (1:00)

- Source: **Xeno-canto** (xeno-canto.org), a public archive of bird recordings, API v3
- **20 species, 60 song recordings each** → 1,185 usable after cleanup
  - mix of North American and European birds (robin, cardinal, nightingale,
    cuckoo, tawny owl, skylark, ...)
- Each recording has its own Creative Commons license; skipped
  "no-derivatives" ones since we trim and resample. Every recordist is credited
  in `ATTRIBUTION.md`
- Split: **919 reference / 266 queries**, split *by recordist* so the same
  person's near-identical recordings can't end up on both sides (that would be
  cheating)

**Show:** a small grid of species photos or names, plus the split numbers.

---

## Slide 5 — Clear vs. muddy audio (1:00)

Play two short clips back-to-back (5 s each, max):

1. **A clear song**: one bird, loud, clean. Something from
   `data/raw_audio_songs/` (e.g. a nightingale or cuckoo; the cuckoo is
   instantly recognizable to an audience).
2. **A "muddy" one**: a call instead of a song, or a recording with other
   birds in it, from the first download (`data/raw_audio/`).

**Say:** the lesson from our first attempt:
- First download mixed **songs and calls ~50/50**. A species' song and its
  call sound *nothing* alike, so the matcher was basically comparing two
  different birds.
- Background noise turned out *not* to be the big problem (we listened —
  the birds were clearly audible).
- Fix: re-downloaded **songs only, no background species**, and lowered the
  frequency band to 300 Hz so low-voiced birds (owl, cuckoo) weren't cut off.
- Result: summary-vector accuracy went from ~21% to ~39%.

**Tip:** test the speakers in the room beforehand. Have a spectrogram image
of each clip on the slide in case the audio doesn't work.

---

## Slide 6 — Turning sound into numbers (0:50)

Keep this short — it's the "black box", not the graded part.

- Take the loudest 10 s of each recording
- Chop it into ~200 frames (~46 ms each); describe each frame with **20 MFCCs**
  (basically "what does the spectrum look like right now")
- So a recording becomes a **200 × 20 grid of numbers**
- Also a **summary vector**: mean and std of each of the 20 numbers → **40 numbers** per recording

**Show:** waveform → spectrogram → MFCC grid, as a 3-step picture.

---

## Slide 7 — Algorithm 1: Dynamic Time Warping (1:30)

- Problem: two birds sing the same song at slightly different speeds /
  with pauses in different places. Comparing frame 1 to frame 1, frame 2 to
  frame 2 doesn't work.
- DTW finds the **best alignment** between the two sequences: it can stretch
  or squish time
- It's a **dynamic program**: fill an n × m table where
  `D[i][j] = cost(i, j) + min(D[i-1][j], D[i][j-1], D[i-1][j-1])`
- Answer is `D[n][m]`

**Show:** the classic DTW picture — two wavy lines with alignment lines
between them, and a grid with the warping path drawn through it. Animate the
table filling in if you have time to make it.

---

## Slide 8 — Algorithm 2: LSH (locality-sensitive hashing) (1:30)

- Brute force = run DTW against **every** reference recording. Accurate, slow.
- LSH idea: **cheap filter, then expensive rerank**
  - Pick k random hyperplanes; each recording's 40-number summary gets one bit
    per hyperplane (which side is it on?) → a k-bit bucket key
  - Similar recordings tend to land in the same bucket
  - Do this with L independent tables to avoid missing neighbors by bad luck
- Query: hash it, grab everything in its buckets (the **candidates**), run DTW
  only on those
- We used **L = 8 tables, k = 8 bits** → ~63 candidates instead of 919 (~7%)

**Show:** 2-D cartoon: points, a couple of random lines cutting the plane,
the query landing in a region with its neighbors.

---

## Slide 9 — Time complexity (1:30)

| | Per query | Notes |
|---|---|---|
| DTW (one pair) | O(nm) | n, m ≈ 200 frames → ~40,000 cells |
| Brute force | O(N · nm) | DTW against all N recordings |
| LSH + DTW | O(L·k·d) hashing + O(\|C\| · nm) rerank | \|C\| = candidate set size |

**Measured:**

| | N = 1,000 | N = 10⁶ |
|---|---|---|
| Brute-force DTW | 9.1 s | ~2.2 hours (extrapolated; fit t ∝ N^0.99) |
| LSH + DTW | 0.62 s | 0.94 s (measured) |

**Show:** `solution/results/fig_scaling.png`.

**Say:**
- Brute force grows as N^0.99 — linear, exactly what O(N·nm) predicts
- Honest caveat: with k fixed, the candidate set is still ~7% of N, so LSH is
  *technically* still O(N), just with a tiny constant. It stays flat at 10⁶
  because we cap DTW at 100 candidates. To keep |C| truly constant, k would
  have to grow like log₂ N.
- Xeno-canto has roughly a million recordings — brute force would take over
  two hours *per query*

---

## Slide 10 — Comparing the two: accuracy & recall (1:30)

Chance = 5% top-1, 15% top-3.

| | Top-1 | Top-3 | Top-5 |
|---|---|---|---|
| Brute-force DTW | 13% | 29% | 43% |
| LSH (L=8, k=8) + DTW | 20% | 36% | 51% |
| Summary vector only (no DTW) | 39% | 58% | 70% |

**Show:** `solution/results/fig_accuracy.png`, then
`solution/results/fig_recall.png`.

**Say:**
- Surprise: the *fast* method was *more* accurate than brute force
- Why: LSH's candidates were already filtered by summary similarity, and the
  summary vector turns out to be the better judge of species
- LSH recall of brute force's top 5 is low (27% at L=8, k=8). More tables /
  fewer bits raise recall (84% at L=16, k=4) but then you're looking at 63% of
  the data — that's the speed/recall tradeoff
- **Why we went this route:** we grade the *algorithms* (DTW correct? LSH
  recall? speedup growing with N?), not species accuracy, because accuracy
  depends mostly on the features and data

---

## Slide 11 — Problems and limitations (1:00)

- **Whole-clip DTW is the weak link**: it forces two 10 s clips to line up
  start to end, but two birds rarely start a phrase at the same moment or
  repeat it the same number of times
- Summary vector and DTW disagree about what's "close" (summary ignores
  timing; DTW cares about it a lot)
- Speed: pure-Python DTW is ~5–8 ms per pair; a naive version calling
  `np.linalg.norm` in the inner loop is ~18× slower
- Small dataset (20 species, ~60 each); mostly European/North American birds
- Data cleaning mattered more than any algorithm tweak (songs vs calls)

---

## Slide 12 — The 2-D map + live demo (1:00)

**Show:** `solution/results/fig_umap.png` — every recording as a dot, colored
by species. This answers question 2 from slide 2: *which songs sound alike*.
Point out a species that clusters tightly and one that's spread out.

**Demo** (have the terminal already open, venv active, in `solution/`):
```
python demo.py --query-id XC431118
```
Prints the top-3 guesses from both searchers with timings. Pick a query you've
tested beforehand that gets it right (the cuckoo is a good one). Have a
screenshot ready as a backup if the demo breaks.

---

## Slide 13 — Use cases, future work, wrap-up (0:50)

**Use cases:**
- "What bird is that?" from a phone recording
- Searching a big archive (like Xeno-canto) for recordings similar to one you have
- Spotting duplicate or mislabeled recordings
- Teaching: we packaged the whole thing as an assignment (handout, starter
  code, tests, dataset) for future algorithms students

**Future work:**
- **Subsequence DTW** — let a query match any stretch of a reference clip
  (the most likely big win)
- Grow k with log N so the candidate set stays constant size
- Faster DTW (Sakoe–Chiba band, Numba/C)
- More species, more recordings

**End:** "Thanks — questions?" with the UMAP image behind it.

---

## Backup / Q&A slides (not counted in time)

- Full recall table for L × k (from `results.json`)
- Feature recipes we tried (mfcc, pcen, logmel...) and why we stuck with
  MFCC (it's what the approved proposal said; pcen_a30 was slightly better)
- How the recordist split works
- AI use: Claude was used for planning, code, and drafting docs; all numbers
  come from running the code

## Checklist before presenting

- [ ] Fill in team names (title slide; README still says "[names]")
- [ ] Confirm course number (4081 vs 4083)
- [ ] Download the Lucio Arese clip locally
- [ ] Pick and test the clear/muddy audio clips + speakers
- [ ] Test `demo.py` on the presenting laptop; screenshot as backup
- [ ] Full run-through with a timer — aim for 13 min
