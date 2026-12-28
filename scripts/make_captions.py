#!/usr/bin/env python3
"""Generate caption .txt files for dataset videos that lack them.

Captions follow the project template:
    inkfinity_anim style animation of {subject}, {action}, {setting}, {camera}

Subject/action/setting/camera can come from a CSV sidecar
(filename,subject,action,setting,camera) or fall back to a safe generic
template that a human/director model must refine before training.

Existing captions are never overwritten unless --overwrite is passed.

Usage:
    python3 make_captions.py --dataset /path/to/dataset
    python3 make_captions.py --dataset /path/to/dataset --csv captions.csv
    python3 make_captions.py --dataset /path/to/dataset --dry-run
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

VIDEO_EXTENSIONS = {".mp4", ".mov", ".webm", ".mkv", ".avi"}
TRIGGER_WORD = "inkfinity_anim"
GENERIC = (
    f"{TRIGGER_WORD} style animation of a person, moving naturally, "
    "in an everyday setting, steady camera"
)


def load_csv(path: Path) -> dict[str, dict[str, str]]:
    rows: dict[str, dict[str, str]] = {}
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            name = (row.get("filename") or "").strip()
            if name:
                rows[name] = {k: (v or "").strip() for k, v in row.items()}
    return rows


def caption_for(video: Path, csv_rows: dict[str, dict[str, str]]) -> str:
    row = csv_rows.get(video.name) or csv_rows.get(str(video))
    if not row:
        return GENERIC
    subject = row.get("subject") or "a person"
    action = row.get("action") or "moving naturally"
    setting = row.get("setting") or "in an everyday setting"
    camera = row.get("camera") or "steady camera"
    return (
        f"{TRIGGER_WORD} style animation of {subject}, {action}, "
        f"{setting}, {camera}"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, help="Dataset directory to scan")
    parser.add_argument("--csv", help="Optional CSV: filename,subject,action,setting,camera")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing captions")
    parser.add_argument("--dry-run", action="store_true", help="Print actions without writing")
    args = parser.parse_args()

    dataset = Path(args.dataset).expanduser().resolve()
    if not dataset.is_dir():
        print(f"ERROR: dataset directory not found: {dataset}", file=sys.stderr)
        return 2

    csv_rows = load_csv(Path(args.csv).expanduser()) if args.csv else {}
    videos = sorted(
        p for p in dataset.rglob("*")
        if p.is_file() and p.suffix.lower() in VIDEO_EXTENSIONS
    )

    created = skipped = generic = 0
    for video in videos:
        caption_path = video.with_suffix(".txt")
        if caption_path.is_file() and not args.overwrite:
            skipped += 1
            continue
        caption = caption_for(video, csv_rows)
        if caption == GENERIC:
            generic += 1
        rel = caption_path.relative_to(dataset)
        if args.dry_run:
            print(f"WOULD WRITE {rel}: {caption}")
        else:
            caption_path.write_text(caption + "\n", encoding="utf-8")
            print(f"WROTE {rel}: {caption}")
        created += 1

    print(
        f"Done. videos={len(videos)} captions_written={created} "
        f"skipped_existing={skipped} generic_needing_refinement={generic}"
    )
    if generic:
        print(
            "WARNING: generic captions must be refined by a human or the "
            "director model before training; vague captions teach vague style."
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
