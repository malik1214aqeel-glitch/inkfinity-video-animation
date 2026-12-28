#!/usr/bin/env python3
"""Validate a video-to-animation paired dataset.

Scans a dataset directory for video files, checks that each video has a
same-name .txt caption, detects exact duplicates by SHA-256 hash, and
reports duration/resolution/fps via ffprobe when available.

No heavy dependencies: standard library only, ffprobe optional.

Usage:
    python3 validate_dataset.py --dataset /path/to/dataset --manifest manifest.json
    python3 validate_dataset.py --dataset /path/to/dataset --strict
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

VIDEO_EXTENSIONS = {".mp4", ".mov", ".webm", ".mkv", ".avi"}
TRIGGER_WORD = "inkfinity_anim"


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def probe_video(path: Path) -> dict | None:
    """Return duration/resolution/fps via ffprobe, or None if unavailable."""
    if shutil.which("ffprobe") is None:
        return None
    cmd = [
        "ffprobe", "-v", "error",
        "-select_streams", "v:0",
        "-show_entries", "stream=width,height,r_frame_rate:format=duration",
        "-of", "json", str(path),
    ]
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
        if result.returncode != 0:
            return None
        data = json.loads(result.stdout)
    except (subprocess.TimeoutExpired, json.JSONDecodeError):
        return None

    info: dict = {}
    streams = data.get("streams") or []
    if streams:
        stream = streams[0]
        info["width"] = stream.get("width")
        info["height"] = stream.get("height")
        rate = stream.get("r_frame_rate", "")
        if "/" in rate:
            num, den = rate.split("/", 1)
            try:
                info["fps"] = round(float(num) / float(den), 3) if float(den) else None
            except ValueError:
                info["fps"] = None
    duration = (data.get("format") or {}).get("duration")
    info["duration_s"] = round(float(duration), 3) if duration else None
    return info


def validate(dataset: Path) -> dict:
    videos = sorted(
        p for p in dataset.rglob("*")
        if p.is_file() and p.suffix.lower() in VIDEO_EXTENSIONS
    )
    entries = []
    missing_captions = []
    empty_captions = []
    missing_trigger = []
    hashes: dict[str, str] = {}
    duplicates = []
    total_duration = 0.0

    for video in videos:
        rel = str(video.relative_to(dataset))
        caption_path = video.with_suffix(".txt")
        caption = None
        if caption_path.is_file():
            caption = caption_path.read_text(encoding="utf-8", errors="replace").strip()
            if not caption:
                empty_captions.append(rel)
            elif TRIGGER_WORD not in caption:
                missing_trigger.append(rel)
        else:
            missing_captions.append(rel)

        file_hash = sha256_of(video)
        if file_hash in hashes:
            duplicates.append({"file": rel, "duplicate_of": hashes[file_hash]})
        else:
            hashes[file_hash] = rel

        probe = probe_video(video)
        if probe and probe.get("duration_s"):
            total_duration += probe["duration_s"]

        entries.append({
            "file": rel,
            "caption_file": str(caption_path.relative_to(dataset)) if caption is not None else None,
            "caption": caption,
            "sha256": file_hash,
            "size_bytes": video.stat().st_size,
            "probe": probe,
        })

    return {
        "dataset": str(dataset),
        "video_count": len(videos),
        "total_duration_s": round(total_duration, 3),
        "missing_captions": missing_captions,
        "empty_captions": empty_captions,
        "missing_trigger_word": missing_trigger,
        "duplicates": duplicates,
        "entries": entries,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, help="Dataset directory to scan")
    parser.add_argument("--manifest", help="Write JSON manifest to this path")
    parser.add_argument(
        "--strict", action="store_true",
        help="Exit non-zero if any caption/trigger/duplicate problem is found",
    )
    args = parser.parse_args()

    dataset = Path(args.dataset).expanduser().resolve()
    if not dataset.is_dir():
        print(f"ERROR: dataset directory not found: {dataset}", file=sys.stderr)
        return 2

    report = validate(dataset)

    print(f"Dataset: {report['dataset']}")
    print(f"Videos: {report['video_count']}")
    print(f"Total duration: {report['total_duration_s']}s")
    print(f"Missing captions: {len(report['missing_captions'])}")
    for item in report["missing_captions"]:
        print(f"  MISSING CAPTION: {item}")
    print(f"Empty captions: {len(report['empty_captions'])}")
    for item in report["empty_captions"]:
        print(f"  EMPTY CAPTION: {item}")
    print(f"Captions missing trigger '{TRIGGER_WORD}': {len(report['missing_trigger_word'])}")
    for item in report["missing_trigger_word"]:
        print(f"  NO TRIGGER: {item}")
    print(f"Exact duplicates: {len(report['duplicates'])}")
    for dup in report["duplicates"]:
        print(f"  DUPLICATE: {dup['file']} == {dup['duplicate_of']}")

    if args.manifest:
        manifest_path = Path(args.manifest).expanduser()
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        manifest_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"Manifest written: {manifest_path}")

    problems = (
        report["missing_captions"] or report["empty_captions"]
        or report["missing_trigger_word"] or report["duplicates"]
    )
    if args.strict and problems:
        print("STRICT: dataset has problems, fix before training.", file=sys.stderr)
        return 1
    if report["video_count"] == 0:
        print("WARNING: no videos found.", file=sys.stderr)
        return 1 if args.strict else 0
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
