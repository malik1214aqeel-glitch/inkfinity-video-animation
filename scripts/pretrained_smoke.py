#!/usr/bin/env python3
"""Pretrained smoke test for Inkfinity AniConvert (fast route).

Dry-run by default: prints the exact plan and downloads nothing.
Pass --run on a Kaggle T4 session to actually load a model and generate
one short vertical clip.

Models:
  fastwan  FastVideo/FastWan2.1-T2V-1.3B-Diffusers (Apache-2.0)
           3-step distilled Wan; text-to-video teacher/preview smoke.
  vace     Wan-AI/Wan2.1-VACE-1.3B-diffusers (official Diffusers repo,
           model_index.json; non-diffusers repo cannot load pipeline)
           Video-to-video editing base; needs --input-video (own/licensed
           clip only) for a real conversion smoke.

Verified Kaggle smoke (2026-12-28, notebook
malik0963/inkfinity-video-animation, GPU T4 x2 15360 MiB each, quota
initially 30h, session ~32 min then stopped, login preserved):
FastWan generated /kaggle/working/output/pretrained_smoke.mp4 in 206.8s:
150264 bytes, 448x832, 49 frames, 16fps, 3.0625s. Quick Save version
"Inkfinity AniConvert smoke". Fixes proven there and baked in below:
  1. huggingface-cli is deprecated; use
     huggingface_hub.snapshot_download.
  2. FastWan weights are 29.2GB, exceeding the 21.0GB /kaggle/working;
     download weights to ephemeral /tmp/models, keep outputs and
     checkpoint metadata in /kaggle/working.
  3. pipe.to("cuda") CUDA-OOMs on T4; use enable_model_cpu_offload()
     plus VAE tiling/slicing.
This smoke is pipeline proof only. Final model stays specialized to one
job: video -> the single merged painterly storybook style, trained in
repeated rounds (SPECIALIZATION.md).

Examples:
  python3 scripts/pretrained_smoke.py                  # dry-run plan
  python3 scripts/pretrained_smoke.py --model vace     # dry-run plan
  python3 scripts/pretrained_smoke.py --run            # Kaggle only
  python3 scripts/pretrained_smoke.py --model vace --run \
      --input-video /kaggle/working/source.mp4 \
      --output /kaggle/working/output/vace_smoke.mp4
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

MODELS = {
    "fastwan": "FastVideo/FastWan2.1-T2V-1.3B-Diffusers",
    "vace": "Wan-AI/Wan2.1-VACE-1.3B-diffusers",
}

# Default prompt = locked style target (STYLE_TARGET.md), original subject.
DEFAULT_PROMPT = (
    "inkfinity_anim style, vertical 9:16 painterly storybook animation, "
    "detailed 2D illustration with matte gouache miniature feel, soft "
    "watercolor washes, fine delicate ink contours, detailed fur and "
    "wool, original dark guardian sheepdog with amber eyes beside a "
    "cream lamb and flock in winter fog, muted fog grey charcoal pale "
    "cream dull olive palette, warm mustard accent, diffuse overcast "
    "light, atmospheric fog, cinematic poster composition, consistent "
    "character identity and markings"
)

DEFAULT_NEGATIVE = (
    "anime, Pixar, glossy 3D, photorealistic, clean vector, thick "
    "cartoon outlines, bright saturated colors, blue sky, polished "
    "plastic clay, chibi, changing face, changing markings, distorted "
    "animal anatomy, melted flock faces, morphing, flicker, text, "
    "watermark"
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Pretrained Wan smoke test (dry-run unless --run).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--model", choices=sorted(MODELS), default="fastwan",
                   help="fastwan = teacher/preview T2V; vace = conversion base")
    p.add_argument("--run", action="store_true",
                   help="actually load model and generate (Kaggle GPU only). "
                        "Without this flag: dry-run, downloads nothing.")
    p.add_argument("--prompt", default=DEFAULT_PROMPT,
                   help="style prompt (default: locked STYLE_TARGET prompt)")
    p.add_argument("--negative-prompt", default=DEFAULT_NEGATIVE)
    p.add_argument("--input-video", type=Path, default=None,
                   help="source clip for --model vace (own/licensed only)")
    p.add_argument("--download-dir", type=Path, default=Path("/tmp/models"),
                   help="ephemeral weights dir; FastWan is 29.2GB and "
                        "exceeds 21.0GB /kaggle/working, so never put "
                        "weights there. Outputs stay in /kaggle/working.")
    p.add_argument("--output", type=Path,
                   default=Path("/kaggle/working/output/pretrained_smoke.mp4"),
                   help="output MP4 path")
    p.add_argument("--width", type=int, default=448,
                   help="frame width; 448x832 vertical fits T4 smoke")
    p.add_argument("--height", type=int, default=832)
    p.add_argument("--frames", type=int, default=49,
                   help="frame count; use 33 or 49 for smoke, 81 max class")
    p.add_argument("--fps", type=int, default=16)
    p.add_argument("--steps", type=int, default=None,
                   help="denoising steps; default 3 for fastwan, 30 for vace")
    p.add_argument("--guidance", type=float, default=None,
                   help="guidance scale; default 1.0 fastwan, 5.0 vace")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def defaults_for(args: argparse.Namespace) -> tuple[int, float]:
    steps = args.steps if args.steps is not None else (
        3 if args.model == "fastwan" else 30)
    guidance = args.guidance if args.guidance is not None else (
        1.0 if args.model == "fastwan" else 5.0)
    return steps, guidance


def print_plan(args: argparse.Namespace) -> None:
    steps, guidance = defaults_for(args)
    print("=" * 64)
    print("PRETRAINED SMOKE PLAN" + ("" if args.run else " (DRY-RUN)"))
    print("=" * 64)
    print(f"Model:      {args.model} -> {MODELS[args.model]} (Apache-2.0)")
    print(f"Resolution: {args.width}x{args.height} vertical")
    print(f"Frames:     {args.frames} @ {args.fps}fps "
          f"(~{args.frames / args.fps:.1f}s)")
    print(f"Steps:      {steps}   Guidance: {guidance}   Seed: {args.seed}")
    print(f"Input:      {args.input_video or '(text-to-video, no input)'}")
    print(f"Weights:    snapshot_download -> {args.download_dir} "
          "(ephemeral /tmp; 29.2GB FastWan exceeds /kaggle/working)")
    print("Memory:     enable_model_cpu_offload() + VAE tiling/slicing "
          "(pipe.to('cuda') OOMs on T4)")
    print(f"Output:     {args.output}")
    print(f"Prompt:     {args.prompt[:160]}...")
    if args.model == "vace" and not args.input_video:
        print("NOTE: vace conversion needs --input-video (own/licensed clip).")
    if not args.run:
        print("\nDry-run only: nothing downloaded, no GPU used.")
        print("On Kaggle T4, re-run with --run to execute this plan.")


def load_frames(path: Path, width: int, height: int, max_frames: int):
    """Load source frames for VACE using imageio if available."""
    try:
        import imageio.v3 as iio
    except ImportError:
        raise SystemExit(
            "imageio is required to read --input-video. On Kaggle run: "
            "pip install imageio imageio-ffmpeg")
    from PIL import Image

    frames = []
    for frame in iio.imiter(path):
        img = Image.fromarray(frame).convert("RGB").resize((width, height))
        frames.append(img)
        if len(frames) >= max_frames:
            break
    if not frames:
        raise SystemExit(f"No frames read from {path}")
    return frames


def download_weights(repo: str, download_dir: Path) -> Path:
    """Snapshot-download weights to ephemeral /tmp/models.

    Fix 1+2 from the verified 2026-12-28 Kaggle smoke: huggingface-cli
    is deprecated (use huggingface_hub.snapshot_download), and FastWan
    weights (29.2GB) exceed the 21.0GB /kaggle/working, so weights live
    in /tmp and are re-downloaded per session; only outputs/checkpoint
    metadata persist in /kaggle/working.
    """
    try:
        from huggingface_hub import snapshot_download
    except ImportError:
        raise SystemExit(
            "huggingface_hub is not installed. On Kaggle run: "
            "pip install -U huggingface_hub")
    dest = download_dir / repo.split("/")[-1]
    dest.mkdir(parents=True, exist_ok=True)
    print(f"snapshot_download {repo} -> {dest} (ephemeral; not saved)")
    snapshot_download(repo_id=repo, local_dir=str(dest))
    return dest


def enable_low_memory(pipe) -> None:
    """Fix 3: pipe.to('cuda') CUDA-OOMs on T4 16GB.

    Use CPU offload plus VAE tiling/slicing, as proven in the verified
    2026-12-28 FastWan smoke (206.8s, 49f 448x832).
    """
    pipe.enable_model_cpu_offload()
    vae = getattr(pipe, "vae", None)
    if vae is not None:
        if hasattr(vae, "enable_tiling"):
            vae.enable_tiling()
        if hasattr(vae, "enable_slicing"):
            vae.enable_slicing()
    # Some diffusers builds expose these on the pipeline instead.
    for name in ("enable_vae_tiling", "enable_vae_slicing"):
        fn = getattr(pipe, name, None)
        if callable(fn):
            fn()


def run_generation(args: argparse.Namespace) -> None:

    # torchao guard: ALWAYS force-uninstall before diffusers/peft (clean import still breaks peft);
    # uninstall it before diffusers loads (scripts/_runtime.py).
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from _runtime import ensure_ftfy, torchao_guard
    print("torchao:", torchao_guard(), flush=True)
    print("ftfy:",ensure_ftfy(),flush=True)
    try:
        import torch
    except ImportError:
        raise SystemExit(
            "PyTorch is not installed in this environment. Run --run only "
            "inside a Kaggle GPU session (T4 x2) or another CUDA machine.")
    if not torch.cuda.is_available():
        raise SystemExit(
            "CUDA GPU not available. Enable the Kaggle GPU accelerator "
            "(T4 x2) before using --run; dry-run works anywhere.")
    try:
        import diffusers  # noqa: F401
    except ImportError:
        raise SystemExit(
            "diffusers is not installed. On Kaggle run: "
            "pip install -U diffusers transformers accelerate imageio "
            "imageio-ffmpeg")

    steps, guidance = defaults_for(args)
    generator = torch.Generator(device="cuda").manual_seed(args.seed)
    repo = MODELS[args.model]
    import time
    t0 = time.time()
    weights_dir = download_weights(repo, args.download_dir)
    print(f"Loading {repo} from {weights_dir} ...")

    if args.model == "fastwan":
        from diffusers import WanPipeline
        from diffusers.utils import export_to_video

        pipe = WanPipeline.from_pretrained(
            str(weights_dir), torch_dtype=torch.float16)
        enable_low_memory(pipe)  # NOT pipe.to("cuda"): OOM on T4
        result = pipe(
            prompt=args.prompt,
            negative_prompt=args.negative_prompt,
            width=args.width,
            height=args.height,
            num_frames=args.frames,
            num_inference_steps=steps,
            guidance_scale=guidance,
            generator=generator,
        )
        frames = result.frames[0]
    else:  # vace
        if not args.input_video:
            raise SystemExit(
                "--model vace --run needs --input-video (own/licensed clip).")
        if not args.input_video.exists():
            raise SystemExit(f"Input video not found: {args.input_video}")
        try:
            from diffusers import WanVACEPipeline
        except ImportError:
            raise SystemExit(
                "This diffusers build has no WanVACEPipeline. Upgrade on "
                "Kaggle: pip install -U diffusers, then retry. Do not burn "
                "quota retrying blindly.")
        from diffusers.utils import export_to_video

        source_frames = load_frames(
            args.input_video, args.width, args.height, args.frames)
        if not (weights_dir / "model_index.json").is_file():
            raise SystemExit(
                f"VACE weights at {weights_dir} have no model_index.json; "
                "use Wan-AI/Wan2.1-VACE-1.3B-diffusers, not the "
                "non-diffusers Wan-AI/Wan2.1-VACE-1.3B repo.")
        pipe = WanVACEPipeline.from_pretrained(
            str(weights_dir), torch_dtype=torch.float16)
        enable_low_memory(pipe)  # NOT pipe.to("cuda"): OOM on T4
        result = pipe(
            prompt=args.prompt,
            negative_prompt=args.negative_prompt,
            video=source_frames,
            width=args.width,
            height=args.height,
            num_frames=len(source_frames),
            num_inference_steps=steps,
            guidance_scale=guidance,
            generator=generator,
        )
        frames = result.frames[0]

    args.output.parent.mkdir(parents=True, exist_ok=True)
    export_to_video(frames, str(args.output), fps=args.fps)
    size = args.output.stat().st_size if args.output.exists() else 0
    print(f"Saved smoke clip: {args.output} ({size} bytes, "
          f"{args.width}x{args.height}, {len(frames)} frames, "
          f"{args.fps}fps, {len(frames)/args.fps:.4f}s) "
          f"in {time.time()-t0:.1f}s incl. download/load")
    print("Next: score it against STYLE_TARGET.md, log GPU minutes used, "
          "then decide dataset generation. Stop the session when done; "
          "idle GPU burns quota.")


def main() -> int:
    args = parse_args()
    if args.frames not in (33, 49, 61, 81):
        print(f"WARNING: --frames {args.frames} is outside the tested "
              "smoke sizes (33/49/61/81). Wan models prefer 4n+1 frames.")
    print_plan(args)
    if args.run:
        run_generation(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
