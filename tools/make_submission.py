#!/usr/bin/env python3
"""
make_submission.py
==================
Build the files to hand in, into dist/:

  birdmatch_assignment.zip   what students get: handout PDF, starter code
                             (flat folder), provided modules, tests, dataset
  birdmatch_submission.zip   everything for the term project: README, handout
                             and proposal (tex + pdf), reference solution and
                             its results, starter code, instructor tools,
                             dataset, and the student zip above
  birdmatch_raw_audio.zip    (only with --with-audio, ~2 GB) the original
                             recordings + metadata, for rebuilding the dataset

Run from the repo root or tools/:  python tools/make_submission.py [--with-audio]
"""

from __future__ import annotations

import argparse
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SKIP_PARTS = {"__pycache__", ".pytest_cache"}
SKIP_NAMES = {"dtw_query_ref.npz"}   # 2 MB cache, rebuilt by benchmark.py


def add_tree(z, src: Path, dest: str, suffixes=None):
    for p in sorted(src.rglob("*")):
        if p.is_dir() or SKIP_PARTS & set(p.parts) or p.name in SKIP_NAMES:
            continue
        if suffixes and p.suffix not in suffixes:
            continue
        z.write(p, f"{dest}/{p.relative_to(src)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--with-audio", action="store_true")
    ap.add_argument("--raw", default=str(ROOT / "data" / "raw_audio_songs"))
    args = ap.parse_args()
    dist = ROOT / "dist"
    dist.mkdir(exist_ok=True)
    handout_pdf = ROOT / "handout" / "birdmatch_assignment.pdf"
    dataset = ROOT / "birdmatch_dataset.zip"
    for f in (handout_pdf, dataset):
        if not f.exists():
            raise SystemExit(f"missing {f}; build it first (see README)")

    student = dist / "birdmatch_assignment.zip"
    with zipfile.ZipFile(student, "w", zipfile.ZIP_DEFLATED) as z:
        base = "birdmatch_assignment"
        for name in ("dtw.py", "search.py", "benchmark.py"):
            z.write(ROOT / "student_starter" / name, f"{base}/{name}")
        add_tree(z, ROOT / "student_starter" / "tests", f"{base}/tests", {".py"})
        for name in ("audio_features.py", "dataset_loader.py"):
            z.write(ROOT / "blackbox" / name, f"{base}/{name}")
        z.write(handout_pdf, f"{base}/birdmatch_assignment.pdf")
        z.write(dataset, f"{base}/birdmatch_dataset.zip")
        z.writestr(f"{base}/requirements.txt", "numpy\nscipy\nlibrosa\nsoundfile\nmatplotlib\npytest\n")

    full = dist / "birdmatch_submission.zip"
    with zipfile.ZipFile(full, "w", zipfile.ZIP_DEFLATED) as z:
        base = "birdmatch"
        for name in ("README.md", "requirements.txt", "birdmatch_dataset.zip"):
            z.write(ROOT / name, f"{base}/{name}")
        add_tree(z, ROOT / "handout", f"{base}/handout", {".tex", ".pdf", ".png"})
        add_tree(z, ROOT / "solution", f"{base}/solution")
        add_tree(z, ROOT / "student_starter", f"{base}/student_starter")
        add_tree(z, ROOT / "blackbox", f"{base}/blackbox", {".py"})
        add_tree(z, ROOT / "tools", f"{base}/tools", {".py", ".txt", ".json"})
        z.write(student, f"{base}/dist/birdmatch_assignment.zip")

    print(f"wrote {student} ({student.stat().st_size / 1e6:.1f} MB)")
    print(f"wrote {full} ({full.stat().st_size / 1e6:.1f} MB)")

    if args.with_audio:
        raw = Path(args.raw)
        audio = dist / "birdmatch_raw_audio.zip"
        with zipfile.ZipFile(audio, "w", zipfile.ZIP_STORED) as z:   # mp3/wav barely compress
            add_tree(z, raw, "raw_audio_songs")
        print(f"wrote {audio} ({audio.stat().st_size / 1e9:.2f} GB)")


if __name__ == "__main__":
    main()
