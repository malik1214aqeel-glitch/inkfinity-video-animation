#!/usr/bin/env python3
"""Generate teacher dataset clips for Inkfinity AniConvert (batch 1/2+).

Dry-run by default: prints the exact plan/prompts and writes/downloads
nothing. Pass --run inside a Kaggle GPU T4 session to generate clips with
pretrained FastWan2.1-T2V-1.3B (Apache-2.0).

Why this script exists: the committed Kaggle smoke (Version 4,
"Inkfinity AniConvert smoke committed", 377.2s) scored 6/10 against
STYLE_TARGET.md. It proved the clay-puppet miniature-diorama family,
huge dark glossy eyes, mustard scarf, olive robe, no hard outlines and
consistent identity/scale, but it was too bright/saturated with a clear
blue sky, had no overcast fog, looked smooth/polished 3D clay instead
of matte gouache, and the character was chibi/round-headed instead of
elongated. Every prompt below therefore pushes harder on muted palette,
fog-grey overcast sky, rough matte gouache texture and elongated lanky
proportions, and the negative prompt names the smoke's failure modes.

One job only (SPECIALIZATION.md): every clip is an original subject in
the single locked style. No reference-reel characters, scenes or story.

Kaggle lessons baked in:
  * Weights -> ephemeral /tmp/models via snapshot_download (29.2GB
    FastWan exceeds 21.0GB /kaggle/working); clips/captions/manifest
    -> /kaggle/working/dataset_round1.
  * enable_model_cpu_offload() + VAE tiling/slicing (pipe.to("cuda")
    OOMs on T4).
  * Heartbeat print+flush every 2s during silent download/load/
    generation. Kaggle commit Version 3 died with CellTimeoutError
    (IOPub silent >4s during download); heartbeat/flush fixed it and
    Version 4 committed successfully.
  * Resume: existing non-empty clips are skipped, so a stopped session
    can continue without re-burning GPU on finished clips.

Dataset round 1 verified on Kaggle 2026-12-28 (Version 5): 20 clips
448x832, 49 frames, contact sheet scored 6.5/10. Remaining gaps: bright
saturated green/blue still present, limited fog/gouache, character
identity varies between clips, proportions still chibi. Batch 2 therefore
uses even stronger muted fog-grey / matte-gouache / elongated prompts,
a fixed character description repeated verbatim in every prompt, and
negatives naming bright/saturated/blue/chibi failure modes.

Examples:
  python3 scripts/generate_teacher_dataset.py            # dry-run plan
  python3 scripts/generate_teacher_dataset.py --count 20 # dry-run plan
  # Batch 2 (continues numbering/shot cycle after round 1):
  python3 scripts/generate_teacher_dataset.py --count 20 \
      --start-index 21 --seed-base 2000 \
      --output-dir /kaggle/working/dataset_round2 --run
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import threading
import time
from contextlib import contextmanager
from pathlib import Path

MODEL_REPO = "FastVideo/FastWan2.1-T2V-1.3B-Diffusers"  # Apache-2.0
RIGHTS = "teacher-generated-original"

# Locked style core, strengthened after the 6/10 committed smoke:
# mute the palette, kill the blue sky, add fog, roughen the surface,
# elongate the character. Trigger word first, always.
STYLE_CORE = (
    "inkfinity_anim style, vertical 9:16 painterly stop-motion storybook "
    "animation, 2.5D clay-puppet miniature diorama, coarse rough matte "
    "gouache paint texture, visible dry brushstrokes, pigment grain and "
    "uneven hand-painted surface everywhere, hand-painted wobbly edges, "
    "no hard outlines, almost monochrome heavily muted desaturated "
    "fog-grey palette, dull grey-green and olive only, grass dull "
    "olive-grey never bright green, plain fog grey-white overcast sky "
    "with no blue anywhere in the frame, thick atmospheric fog and haze "
    "covering half the frame, distant hills fading into grey fog, "
    "diffuse overcast lighting, soft shadows, shallow depth of field, "
    "blurred foreground, melancholic European folk-tale mood, the same "
    "original character in every clip: tall lanky adult with elongated "
    "proportions, small head on a long thin body, long thin limbs, long "
    "pale face and long nose, huge dark glossy eyes with droopy "
    "eyelids, tiny mouth, spiky black sculpted hair, muted olive-brown "
    "robe, mustard-ochre scarf, simplified rolling hills, round "
    "stylized trees, dry-stone walls, grey gothic castle lost in fog, "
    "cinematic scale contrast, smooth filmic motion with slight "
    "stop-motion texture boil, identical character identity, face, "
    "hair, robe and scarf in every frame, consistent object scale"
)

NEGATIVE_PROMPT = (
    "anime, Pixar, glossy 3D render, photorealistic, live action, clean "
    "vector illustration, hard ink outlines, bright colors, saturated "
    "colors, vivid green, emerald grass, lush green hills, blue sky, "
    "blue anywhere, turquoise, sunny daylight, cheerful colors, smooth "
    "polished 3D clay, glossy plastic surface, clean CGI render, chibi, "
    "round head, big head, cute baby face, baby proportions, short "
    "stubby body, short legs, different character, changing face, "
    "changing hair, changing clothes, modern clothing, text, subtitles, "
    "watermark, logo, extra fingers, distorted faces, melted crowd "
    "faces, changing character design, changing object size, flicker, "
    "morphing anatomy"
)

# The 9 sampled shot types from STYLE_TARGET.md, original subjects only.
# (slug, subject/action, setting, camera)
SHOT_TYPES = [
    ("aerial_tiny_figure",
     "the lanky character walking alone carrying a small slate-grey lantern",
     "vast foggy rolling moss-green hills with a winding dirt path and "
     "one round tree",
     "extreme aerial top-down shot, tiny figure in a huge landscape, "
     "slow drift"),
    ("face_closeup_scarf",
     "the lanky character's long pale face turning slowly toward camera, "
     "mustard-ochre scarf lifting in the wind",
     "fog-grey hillside soft and blurred behind",
     "extreme face close-up, shallow depth of field, gentle push-in"),
    ("hands_round_object",
     "long thin hands carefully holding a smooth round slate-grey stone "
     "orb",
     "muted olive hills and dry-stone wall behind, fog in the valley",
     "extreme close-up on hands and orb, slow tilt up"),
    ("tracking_rolling_object",
     "the lanky character hurrying beside a large round stone ball "
     "rolling down a path, scarf trailing",
     "foggy hillside path with round trees and a dry-stone wall",
     "tracking shot alongside the rolling ball, strong motion blur"),
    ("topdown_stone_wall",
     "the lanky character walking along a long dry-stone wall crossing "
     "dull green grass",
     "top-down miniature landscape, fog patches over the field",
     "top-down aerial shot following the wall line"),
    ("fearful_face_stone",
     "the lanky character's fearful face pressed near a rough stone "
     "wall, huge dark eyes glancing sideways",
     "grey stone texture filling the background, cold fog light",
     "tight face close-up, slight handheld sway"),
    ("castle_in_fog",
     "the tiny lanky character approaching a grey gothic castle with "
     "steep roofs and small dark windows",
     "castle half-lost in thick fog above muted hills",
     "wide low shot, character small against the castle, slow push-in"),
    ("foggy_hill_crowd",
     "a small crowd of gaunt elongated villagers in muted brown grey "
     "and olive robes standing still in fog",
     "foggy hilltop with round trees barely visible behind",
     "medium wide shot, slow lateral drift, faces simple and stable"),
    ("low_angle_crowd",
     "gaunt elongated villagers raising thin arms toward a grey sky, "
     "mustard scarf visible on one figure",
     "open foggy hill under flat overcast grey-white sky",
     "low-angle shot looking up at the crowd, slow rise"),
]

# Small original variations so repeated shot types (count > 9) differ
# without leaving the locked style.
VARIATIONS = [
    "early morning fog, lantern unlit",
    "wind moving the scarf and grass",
    "thin drizzle haze, wet stone sheen only on the wall",
    "dusk-grey light, colder palette",
    "fog thinning for a moment then closing again",
]


def clip_plan(count: int, seed_base: int,
              start_index: int = 1) -> list[dict]:
    """Deterministic plan: cycle the 9 shot types, vary seed/setting.

    start_index continues global numbering for later batches (batch 2:
    --start-index 21), so file names, shot-type cycle and variations
    continue where round 1 stopped instead of repeating clip_0001.
    """
    if start_index < 1:
        raise ValueError("start_index must be >= 1")
    plan = []
    for i in range(count):
        g = start_index - 1 + i  # global zero-based position
        slug, subject, setting, camera = SHOT_TYPES[g % len(SHOT_TYPES)]
        variation = VARIATIONS[(g // len(SHOT_TYPES)) % len(VARIATIONS)]
        prompt = (f"{STYLE_CORE}, {subject}, {setting}, {camera}, "
                  f"{variation}")
        caption = (
            f"inkfinity_anim style animation of {subject}, {setting}, "
            f"{camera}, {variation}, painterly stop-motion miniature "
            "diorama, rough matte gouache texture, no hard outlines, "
            "muted moss green olive and fog grey palette, mustard-ochre "
            "accent, diffuse overcast light, thick atmospheric fog, "
            "soft shadows, shallow depth of field, elongated lanky "
            "character, consistent character identity"
        )
        plan.append({
            "index": start_index + i,
            "file": f"clip_{start_index + i:04d}_{slug}.mp4",
            "shot_type": slug,
            "prompt": prompt,
            "negative_prompt": NEGATIVE_PROMPT,
            "caption": caption,
            "seed": seed_base + i,
            "rights": RIGHTS,
        })
    return plan


@contextmanager
def heartbeat(label: str, interval: float = 2.0):
    """Print+flush every `interval`s so Kaggle commit IOPub never goes
    silent >4s (Version 3 CellTimeoutError; heartbeat fixed Version 4).
    """
    stop = threading.Event()
    start = time.time()

    def beat() -> None:
        while not stop.wait(interval):
            print(f"[heartbeat] {label}: {time.time() - start:.0f}s "
                  "elapsed", flush=True)

    thread = threading.Thread(target=beat, daemon=True)
    print(f"[heartbeat] {label}: start", flush=True)
    thread.start()
    try:
        yield
    finally:
        stop.set()
        thread.join(timeout=interval + 1)
        print(f"[heartbeat] {label}: done in {time.time() - start:.1f}s",
              flush=True)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="FastWan teacher dataset clips, batch 1/2+ "
                    "(dry-run unless --run).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--run", action="store_true",
                   help="actually generate (Kaggle GPU only). Without "
                        "this flag: dry-run, writes/downloads nothing.")
    p.add_argument("--count", type=int, default=20,
                   help="number of teacher clips to plan/generate")
    p.add_argument("--start-index", type=int, default=1,
                   help="global clip number of first clip in this "
                        "batch (batch 2 after 20 round-1 clips: 21); "
                        "continues file names and shot-type cycle")
    p.add_argument("--output-dir", type=Path,
                   default=Path("/kaggle/working/dataset_round1"),
                   help="dataset root; clips go in <output-dir>/clips")
    p.add_argument("--download-dir", type=Path, default=Path("/tmp/models"),
                   help="ephemeral weights dir (29.2GB exceeds "
                        "/kaggle/working)")
    p.add_argument("--width", type=int, default=448)
    p.add_argument("--height", type=int, default=832)
    p.add_argument("--frames", type=int, default=49)
    p.add_argument("--fps", type=int, default=16)
    p.add_argument("--steps", type=int, default=3,
                   help="FastWan distilled steps")
    p.add_argument("--guidance", type=float, default=1.0)
    p.add_argument("--seed-base", type=int, default=1000,
                   help="clip i uses seed seed-base + i - 1")
    p.add_argument("--force", action="store_true",
                   help="regenerate clips even if they already exist "
                        "(default: resume/skip existing)")
    return p.parse_args()


def print_plan(args: argparse.Namespace, plan: list[dict]) -> None:
    clips_dir = args.output_dir / "clips"
    print("=" * 64)
    print("TEACHER DATASET BATCH" + ("" if args.run else " (DRY-RUN)"))
    print("=" * 64)
    print(f"Model:      {MODEL_REPO} (Apache-2.0, teacher only)")
    print(f"Start:      clip_{args.start_index:04d} "
          f"(seed-base {args.seed_base})")
    print(f"Clips:      {len(plan)} x {args.width}x{args.height}, "
          f"{args.frames} frames @ {args.fps}fps "
          f"(~{args.frames / args.fps:.1f}s each)")
    print(f"Shot types: {len(SHOT_TYPES)} locked types cycled "
          f"({', '.join(s for s, *_ in SHOT_TYPES)})")
    print(f"Weights:    snapshot_download -> {args.download_dir} "
          "(ephemeral /tmp)")
    print("Memory:     enable_model_cpu_offload() + VAE tiling/slicing")
    print("Heartbeat:  print+flush every 2s (Kaggle commit IOPub fix)")
    print(f"Output:     {clips_dir}/clip_*.mp4 + .txt captions, "
          f"{args.output_dir}/captions.csv, "
          f"{args.output_dir}/manifest.json")
    print(f"Rights:     {RIGHTS} (original subjects, one locked style)")
    print(f"Resume:     {'--force: regenerate all' if args.force else 'skip existing non-empty clips'}")
    for item in plan:
        exists = (clips_dir / item["file"]).is_file() and \
            (clips_dir / item["file"]).stat().st_size > 0
        state = "exists, will skip" if exists and not args.force \
            else "to generate"
        print(f"  {item['index']:>3}. {item['file']} "
              f"seed={item['seed']} [{state}]")
    print(f"\nExample prompt:\n  {plan[0]['prompt'][:320]}...")
    print(f"Negative:\n  {NEGATIVE_PROMPT[:240]}...")
    if not args.run:
        print("\nDry-run only: nothing written, nothing downloaded, "
              "no GPU used.")
        print("On Kaggle T4, re-run with --run to execute this plan.")


def download_weights(download_dir: Path) -> Path:
    try:
        from huggingface_hub import snapshot_download
    except ImportError:
        raise SystemExit(
            "huggingface_hub is not installed. On Kaggle run: "
            "pip install -U huggingface_hub")
    dest = download_dir / MODEL_REPO.split("/")[-1]
    dest.mkdir(parents=True, exist_ok=True)
    with heartbeat(f"snapshot_download {MODEL_REPO} -> {dest}"):
        snapshot_download(repo_id=MODEL_REPO, local_dir=str(dest))
    return dest


def enable_low_memory(pipe) -> None:
    """CPU offload + VAE tiling/slicing; pipe.to('cuda') OOMs on T4."""
    pipe.enable_model_cpu_offload()
    vae = getattr(pipe, "vae", None)
    if vae is not None:
        if hasattr(vae, "enable_tiling"):
            vae.enable_tiling()
        if hasattr(vae, "enable_slicing"):
            vae.enable_slicing()
    for name in ("enable_vae_tiling", "enable_vae_slicing"):
        fn = getattr(pipe, name, None)
        if callable(fn):
            fn()


def write_metadata(args: argparse.Namespace, plan: list[dict]) -> None:
    """captions.csv + per-clip .txt + manifest.json (resume-safe)."""
    clips_dir = args.output_dir / "clips"
    args.output_dir.mkdir(parents=True, exist_ok=True)
    clips_dir.mkdir(parents=True, exist_ok=True)

    with open(args.output_dir / "captions.csv", "w", newline="",
              encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["filename", "caption"])
        for item in plan:
            writer.writerow([item["file"], item["caption"]])
            # Same-name .txt so scripts/validate_dataset.py passes.
            (clips_dir / item["file"]).with_suffix(".txt").write_text(
                item["caption"] + "\n", encoding="utf-8")

    manifest = {
        "dataset": args.output_dir.name,
        "start_index": args.start_index,
        "seed_base": args.seed_base,
        "model": MODEL_REPO,
        "rights": RIGHTS,
        "style": "inkfinity_anim single locked style "
                 "(SPECIALIZATION.md / STYLE_TARGET.md)",
        "width": args.width, "height": args.height,
        "frames": args.frames, "fps": args.fps,
        "steps": args.steps, "guidance": args.guidance,
        "clips": [],
    }
    for item in plan:
        path = clips_dir / item["file"]
        manifest["clips"].append({
            **item,
            "path": str(path),
            "exists": path.is_file() and path.stat().st_size > 0,
            "bytes": path.stat().st_size if path.is_file() else 0,
            "width": args.width, "height": args.height,
            "frames": args.frames, "fps": args.fps,
        })
    (args.output_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {args.output_dir}/captions.csv and manifest.json "
          f"({len(plan)} clips)", flush=True)


def run_generation(args: argparse.Namespace, plan: list[dict]) -> None:
    try:
        import torch
    except ImportError:
        raise SystemExit(
            "PyTorch is not installed. Run --run only inside a Kaggle "
            "GPU session (T4 x2) or another CUDA machine.")
    if not torch.cuda.is_available():
        raise SystemExit(
            "CUDA GPU not available. Enable the Kaggle GPU accelerator "
            "(T4 x2) before using --run; dry-run works anywhere.")
    try:
        import diffusers  # noqa: F401
    except ImportError:
        raise SystemExit(
            "diffusers is not installed. On Kaggle run: pip install -U "
            "diffusers transformers accelerate imageio imageio-ffmpeg")

    clips_dir = args.output_dir / "clips"
    clips_dir.mkdir(parents=True, exist_ok=True)
    todo = [item for item in plan
            if args.force
            or not ((clips_dir / item["file"]).is_file()
                    and (clips_dir / item["file"]).stat().st_size > 0)]
    skipped = len(plan) - len(todo)
    print(f"Resume: {skipped} existing clip(s) skipped, "
          f"{len(todo)} to generate.", flush=True)
    write_metadata(args, plan)
    if not todo:
        print("Nothing to generate. Validate with: python3 "
              "scripts/validate_dataset.py --dataset "
              f"{args.output_dir} --strict", flush=True)
        return

    from diffusers import WanPipeline
    from diffusers.utils import export_to_video

    weights_dir = download_weights(args.download_dir)
    with heartbeat(f"loading {MODEL_REPO} from {weights_dir}"):
        pipe = WanPipeline.from_pretrained(
            str(weights_dir), torch_dtype=torch.float16)
        enable_low_memory(pipe)  # NOT pipe.to("cuda"): OOM on T4

    t0 = time.time()
    for n, item in enumerate(todo, 1):
        out = clips_dir / item["file"]
        generator = torch.Generator(device="cuda").manual_seed(
            item["seed"])
        with heartbeat(f"clip {n}/{len(todo)} {item['file']} "
                       f"seed={item['seed']}"):
            result = pipe(
                prompt=item["prompt"],
                negative_prompt=item["negative_prompt"],
                width=args.width,
                height=args.height,
                num_frames=args.frames,
                num_inference_steps=args.steps,
                guidance_scale=args.guidance,
                generator=generator,
            )
            export_to_video(result.frames[0], str(out), fps=args.fps)
        print(f"Saved {out} ({out.stat().st_size} bytes) "
              f"[{n}/{len(todo)}, {(time.time() - t0) / 60:.1f} min "
              "elapsed]", flush=True)
        # Refresh manifest after each clip so a stopped session still
        # leaves accurate resume state.
        write_metadata(args, plan)

    print(f"Dataset batch done: {len(todo)} generated, {skipped} "
          f"skipped, {(time.time() - t0) / 60:.1f} min generation. "
          "Next: score/filter clips, then validate precisely: python3 "
          "scripts/validate_dataset.py --dataset "
          f"{args.output_dir} --strict"
          "  (--dataset is required; omitting it was the Version 5 "
          "validation failure). Then LoRA round 1. Stop the session; "
          "idle GPU burns quota.", flush=True)


def main() -> int:
    args = parse_args()
    if args.count < 1:
        raise SystemExit("--count must be >= 1")
    if args.start_index < 1:
        raise SystemExit("--start-index must be >= 1")
    if args.frames not in (33, 49, 61, 81):
        print(f"WARNING: --frames {args.frames} is outside the tested "
              "sizes (33/49/61/81). Wan models prefer 4n+1 frames.")
    plan = clip_plan(args.count, args.seed_base, args.start_index)
    print_plan(args, plan)
    if args.run:
        run_generation(args, plan)
    return 0


if __name__ == "__main__":
    sys.exit(main())
