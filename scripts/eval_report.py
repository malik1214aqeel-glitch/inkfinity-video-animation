#!/usr/bin/env python3
"""Generate an evaluation checklist/report for a trained LoRA checkpoint.

Creates a Markdown report with the fixed golden-set scoring rubric from
README.md success criteria. Optionally pre-fills checkpoint metadata and
lists output clips found in a directory. Scores are filled by a human or
the director QC model after watching the clips; this script never invents
scores.

Usage:
    python3 eval_report.py --checkpoint lora_v1 --outputs /path/to/outputs --out EVAL_lora_v1.md
    python3 eval_report.py --checkpoint lora_v1 --gpu-hours 10 --steps 2000
"""

from __future__ import annotations

import argparse
import sys
from datetime import date
from pathlib import Path

VIDEO_EXTENSIONS = {".mp4", ".mov", ".webm", ".mkv", ".avi"}

CRITERIA = [
    ("Style match", "Target animation style is recognizable vs STYLE_TARGET.md"),
    ("Identity stability", "Same character, clothes, background across the clip"),
    ("Motion fidelity", "Movement follows source video; no frozen/melting motion"),
    ("Flicker", "Low enough to watch without distraction"),
    ("Faces and hands", "No breakage in normal, non-extreme motion"),
    ("Stitch quality", "Chunk joins invisible, audio restored exactly"),
    ("Cost/time", "Inference time per 5s measured and sellable"),
]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, help="Checkpoint/model version name")
    parser.add_argument("--outputs", help="Directory containing generated test clips")
    parser.add_argument("--dataset-version", default="", help="Dataset version used")
    parser.add_argument("--steps", default="", help="Training steps completed")
    parser.add_argument("--gpu-hours", default="", help="GPU hours spent on this run")
    parser.add_argument("--out", help="Write report to this path (default: print only)")
    args = parser.parse_args()

    clips: list[str] = []
    if args.outputs:
        out_dir = Path(args.outputs).expanduser()
        if not out_dir.is_dir():
            print(f"ERROR: outputs directory not found: {out_dir}", file=sys.stderr)
            return 2
        clips = sorted(
            str(p.relative_to(out_dir))
            for p in out_dir.rglob("*")
            if p.is_file() and p.suffix.lower() in VIDEO_EXTENSIONS
        )

    lines = [
        f"# Evaluation Report — {args.checkpoint}",
        "",
        f"- Date: {date.today().isoformat()}",
        f"- Dataset version: {args.dataset_version or '______'}",
        f"- Training steps: {args.steps or '______'}",
        f"- GPU hours spent: {args.gpu_hours or '______'}",
        f"- Test clips: {len(clips)}",
        "",
        "## Test Clips (held-out golden set only)",
        "",
    ]
    if clips:
        lines += [f"- [ ] `{clip}`" for clip in clips]
    else:
        lines.append("- [ ] ______ (no outputs directory given)")
    lines += [
        "",
        "## Scoring (1 = fail, 3 = usable, 5 = sellable)",
        "",
        "| Criterion | What to check | Score | Notes |",
        "| --- | --- | ---: | --- |",
    ]
    for name, check in CRITERIA:
        lines.append(f"| {name} | {check} | /5 | |")
    lines += [
        "",
        "## Failure Modes Observed",
        "",
        "- Identity drift: ______",
        "- Flicker hotspots: ______",
        "- Face/hand breakage: ______",
        "- Background warping: ______",
        "- Text/logo artifacts: ______",
        "",
        "## Decision",
        "",
        "- [ ] Ship as service/API demo",
        "- [ ] Train round 2 with data fixes: ______",
        "- [ ] Change config (rank/lr/steps/controls): ______",
        "- [ ] Stop this direction, reason: ______",
        "",
        "## Next Run Changes (one variable at a time)",
        "",
        "1. ______",
        "",
    ]
    report = "\n".join(lines)

    if args.out:
        out_path = Path(args.out).expanduser()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(report, encoding="utf-8")
        print(f"Report written: {out_path}")
    else:
        print(report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
