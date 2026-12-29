#!/usr/bin/env python3
"""Train the inkfinity_anim style LoRA on Kaggle T4 (diffusers + peft).

Dry-run by default: scans the dataset, checks captions, prints the exact
plan and imports no torch / downloads nothing. Pass --run inside a Kaggle
GPU T4 session to train.

Design (from package docs only: PRETRAINED_MODELS.md, configs/,
STYLE_TARGET.md, SPECIALIZATION.md):

* One job only: teach the single merged painterly storybook style.
  Every training caption must contain the trigger ``inkfinity_anim``;
  clips without it are rejected before any GPU work.
* Base transformer: the FastWan2.1-T2V-1.3B diffusers weights already
  proven on Kaggle (206.8s smoke, CPU offload + VAE tiling/slicing),
  expected at /tmp/models/FastWan2.1-T2V-1.3B-Diffusers (29.2GB exceeds
  the 21.0GB /kaggle/working, so weights stay ephemeral in /tmp).
  Only a small LoRA (rank 16 default, 32 optional) is trained; the
  adapter is saved to /kaggle/working/lora_round1.
* Memory strategy for T4 16GB: VAE + text encoder are used once to
  precompute latents + prompt embeddings per clip (tiny: a 49-frame
  448x832 clip is ~1.2M latent values), then freed. Only the frozen
  fp16 transformer + trainable LoRA + AdamW state live on GPU during
  training, with gradient checkpointing and batch size 1 +
  gradient accumulation. CPU offload (enable_model_cpu_offload) is an
  inference trick and is NOT used for the trainable transformer.
* Objective: flow matching, matching the Wan scheduler family.
  sigma ~ sigmoid(N(0,1)) (logit-normal, as in configs/
  wan_lora_config.toml timestep_sample_method), noisy latent
  x = (1-sigma)*latent + sigma*noise, timestep = sigma*1000,
  target velocity = noise - latent, MSE loss.
* Checkpoint/resume: every --save-every optimizer steps, save the LoRA
  adapter + optimizer/RNG/step state to
  <output-dir>/checkpoint-XXXXXX; keep the last 3. --resume auto
  continues from the newest checkpoint. Heartbeat print+flush every 2s
  during silent load/encode phases (Kaggle commit IOPub fix, Version 3
  CellTimeoutError -> Version 4 heartbeat).
* Before training, validate precisely (the Version 5 failure was a
  missing required argument):
      python3 scripts/validate_dataset.py \
          --dataset /kaggle/working/dataset_round1 --strict

Known risks / exact blockers (not faked, must be proven on Kaggle):
1. diffusers Wan component/forward signatures vary by version. This
   script introspects at runtime (pipe.encode_prompt, vae.encode,
   transformer forward kwargs) and fails with the exact mismatch
   instead of silently training wrong. First Kaggle run must be a
   smoke: --max-steps 5 --save-every 5, then resume once.
2. LoRA target module names are matched by suffix
   (to_q/to_k/to_v/to_out.0/net.0.proj/net.2); if a diffusers build
   renames them, the script aborts listing real module names.
3. Training on the distilled FastWan transformer: the adapter learns
   style on that transformer; loading it into Wan2.1-VACE-1.3B for
   conversion must be verified (attention/ffn shapes should match,
   VACE input conditioning differs). If transfer fails, retrain the
   same script against VACE weights via --model-dir/--model-repo.
4. T4 has no bf16 advantage; fp16 base + fp32 LoRA/optimizer is used.
   Seconds/step is unmeasured until the Kaggle smoke.

Examples:
  python3 scripts/train_lora.py                 # dry-run plan
  python3 scripts/train_lora.py --run --smoke  # 4 clips, 33f, ckpt@5
  python3 scripts/train_lora.py --run --max-clips 4 --frames 33 --max-steps 5 --save-every 5 --grad-accum 1
  python3 scripts/train_lora.py --run --resume auto
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import shutil
import sys
import threading
import time
import traceback
from contextlib import contextmanager
from pathlib import Path

TRIGGER = "inkfinity_anim"
DEFAULT_MODEL_REPO = "FastVideo/FastWan2.1-T2V-1.3B-Diffusers"  # Apache-2.0
VIDEO_EXTENSIONS = {".mp4", ".mov", ".webm", ".mkv", ".avi"}
LORA_TARGET_SUFFIXES = ["to_q", "to_k", "to_v", "to_out.0",
                        "net.0.proj", "net.2"]


@contextmanager
def heartbeat(label: str, interval: float = 2.0):
    """Print+flush every 2s: Kaggle commit IOPub must never go silent
    >4s (Version 3 CellTimeoutError; heartbeat fixed Version 4)."""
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


def scan_dataset(dataset: Path) -> list[dict]:
    """Clips + captions; reject missing/empty/trigger-less captions."""
    if not dataset.is_dir():
        raise SystemExit(
            f"Dataset directory not found: {dataset}\n"
            "Generate it first (scripts/generate_teacher_dataset.py) "
            "and validate precisely:\n"
            f"  python3 scripts/validate_dataset.py --dataset "
            f"{dataset} --strict")
    clips = []
    problems = []
    for video in sorted(dataset.rglob("*")):
        if not (video.is_file()
                and video.suffix.lower() in VIDEO_EXTENSIONS):
            continue
        caption_path = video.with_suffix(".txt")
        caption = ""
        if caption_path.is_file():
            caption = caption_path.read_text(
                encoding="utf-8", errors="replace").strip()
        if not caption:
            problems.append(f"{video.name}: missing/empty caption")
        elif TRIGGER not in caption:
            problems.append(
                f"{video.name}: caption missing trigger '{TRIGGER}'")
        else:
            clips.append({"video": video, "caption": caption})
    if problems:
        raise SystemExit(
            "Dataset rejected before training (one-style rule):\n  "
            + "\n  ".join(problems)
            + f"\nFix captions, then validate: python3 "
              f"scripts/validate_dataset.py --dataset {dataset} --strict")
    if not clips:
        raise SystemExit(f"No captioned video clips found under {dataset}")
    return clips


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="inkfinity_anim style LoRA training, Kaggle T4 "
                    "(dry-run unless --run).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--run", action="store_true",
                   help="actually train (Kaggle GPU only). Without "
                        "this flag: dry-run, imports no torch, "
                        "downloads nothing.")
    p.add_argument("--dataset", type=Path,
                   default=Path("/kaggle/working/dataset_round1"),
                   help="dataset root (clips/ + same-name .txt captions)")
    p.add_argument("--output-dir", type=Path,
                   default=Path("/kaggle/working/lora_round1"),
                   help="LoRA adapter + checkpoints destination")
    p.add_argument("--model-dir", type=Path,
                   default=Path("/tmp/models/"
                                "FastWan2.1-T2V-1.3B-Diffusers"),
                   help="ephemeral diffusers weights dir")
    p.add_argument("--model-repo", default=DEFAULT_MODEL_REPO,
                   help="HF repo to snapshot_download into --model-dir "
                        "if missing (Apache-2.0 bases only)")
    p.add_argument("--rank", type=int, choices=(16, 32), default=16,
                   help="LoRA rank (16 first on T4; 32 if underfit)")
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--smoke", action="store_true",
                   help="fast smoke preset: --max-clips 4 --frames 33 "
                        "--max-steps 5 --save-every 5 --grad-accum 1 "
                        "(explicit flags override)")
    p.add_argument("--max-clips", type=int, default=0,
                   help="encode/train only first N clips (0=all; "
                        "smoke: 4). Encoding all clips before step 1 "
                        "wasted Version 8 quota.")
    p.add_argument("--max-steps", type=int, default=None,
                   help="optimizer steps (default 200; smoke 5)")
    p.add_argument("--grad-accum", type=int, default=None)
    p.add_argument("--save-every", type=int, default=None,
                   help="checkpoint every N optimizer steps; always "
                        "clamped so final/smoke step checkpoints")
    p.add_argument("--resume", default="",
                   help="'auto' = newest checkpoint in --output-dir, "
                        "or an explicit checkpoint directory")
    p.add_argument("--width", type=int, default=448)
    p.add_argument("--height", type=int, default=832)
    p.add_argument("--frames", type=int, choices=(33, 49), default=None,
                   help="frames per clip (default 33 smoke/fast; "
                        "49 only for full runs)")
    p.add_argument("--cache-dir", type=Path, default=None,
                   help="latent+embed cache (default "
                        "<output-dir>/latent_cache); reruns skip "
                        "VAE/text encoding for cached clips")
    p.add_argument("--vae-tiling", action="store_true",
                   help="force VAE tiling (slow; default off, "
                        "auto-enabled only on CUDA OOM retry)")
    p.add_argument("--error-file", type=Path,
                   default=Path("/kaggle/working/lora_error.txt"),
                   help="full traceback destination on failure")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()

def resolve_args(args):
    """Smoke preset + safe defaults; explicit flags win."""
    if args.smoke:
        if args.max_clips == 0: args.max_clips = 4
        if args.frames is None: args.frames = 33
        if args.max_steps is None: args.max_steps = 5
        if args.save_every is None: args.save_every = 5
        if args.grad_accum is None: args.grad_accum = 1
    if args.frames is None: args.frames = 33
    if args.max_steps is None: args.max_steps = 200
    if args.grad_accum is None: args.grad_accum = 4
    if args.save_every is None: args.save_every = 50
    # Guarantee a checkpoint at/before the final step (smoke: step 5).
    args.save_every = min(args.save_every, args.max_steps)
    if args.cache_dir is None:
        args.cache_dir = args.output_dir / "latent_cache"
    return args


def print_plan(args: argparse.Namespace, clips: list[dict]) -> None:
    print("=" * 64)
    print("INKFINITY_ANIM LORA TRAINING" + ("" if args.run else " (DRY-RUN)"))
    print("=" * 64)
    print(f"Dataset:    {args.dataset} ({len(clips)} clips selected"
          f"{' (smoke subset)' if args.max_clips else ''}, "
          f"all with trigger '{TRIGGER}')")
    for clip in clips[:5]:
        print(f"  - {clip['video'].name}: {clip['caption'][:80]}...")
    if len(clips) > 5:
        print(f"  ... and {len(clips) - 5} more")
    print(f"Validate:   python3 scripts/validate_dataset.py "
          f"--dataset {args.dataset} --strict   (--dataset required)")
    print(f"Base:       {args.model_repo} -> {args.model_dir} "
          "(ephemeral /tmp; snapshot_download if missing)")
    print(f"LoRA:       rank {args.rank}, alpha {args.rank}, targets "
          f"{LORA_TARGET_SUFFIXES}, lr {args.lr}")
    print(f"Clips:      {args.width}x{args.height}, {args.frames} frames, "
          "batch 1, grad-accum "
          f"{args.grad_accum}, gradient checkpointing")
    print(f"Cache:      {args.cache_dir} (latent+embeds; hit=skip encode)")
    print("Memory:     GPU VAE+text encode (tiling only on OOM), free "
          "VAE/text encoder, train fp16 transformer + LoRA on GPU")
    print("Objective:  flow matching, logit-normal sigma, "
          "velocity MSE")
    print(f"Steps:      {args.max_steps} optimizer steps, checkpoint "
          f"every {args.save_every} -> {args.output_dir} "
          "(keep last 3, --resume auto)")
    print("Heartbeat:  print+flush every 2s (Kaggle commit IOPub fix)")
    if not args.run:
        print("\nDry-run only: no torch imported, nothing downloaded, "
              "no GPU used.")
        print("On Kaggle T4, smoke first: --run --smoke (4 clips, "
              "33f, checkpoint at step 5), prove --resume auto, "
              "then the real run.")


# ----------------------------------------------------------------------
# Training (Kaggle GPU only; imported lazily so dry-run stays stdlib)
# ----------------------------------------------------------------------

def load_video_frames(path: Path, width: int, height: int, frames: int):
    """Read/resize/pad a clip to [frames, height, width, 3] uint8."""
    try:
        import imageio.v3 as iio
        import numpy as np
        from PIL import Image
    except ImportError as exc:
        raise SystemExit(
            "imageio/numpy/Pillow required. On Kaggle: pip install "
            "imageio imageio-ffmpeg pillow numpy") from exc
    out = []
    for frame in iio.imiter(path):
        img = Image.fromarray(frame).convert("RGB").resize((width, height))
        out.append(np.asarray(img))
        if len(out) >= frames:
            break
    if not out:
        raise SystemExit(f"No frames read from {path}")
    while len(out) < frames:  # pad by repeating last frame
        out.append(out[-1])
    return np.stack(out)


def ensure_weights(args: argparse.Namespace) -> Path:
    if (args.model_dir / "model_index.json").is_file():
        return args.model_dir
    try:
        from huggingface_hub import snapshot_download
    except ImportError as exc:
        raise SystemExit(
            "huggingface_hub missing. On Kaggle: pip install -U "
            "huggingface_hub") from exc
    args.model_dir.mkdir(parents=True, exist_ok=True)
    with heartbeat(f"snapshot_download {args.model_repo}"):
        snapshot_download(repo_id=args.model_repo,
                          local_dir=str(args.model_dir))
    return args.model_dir


def _cache_key(args, clip) -> str:
    st = clip["video"].stat()
    raw = (f"{clip['video']}|{st.st_size}|{int(st.st_mtime)}|"
           f"{args.width}x{args.height}x{args.frames}|{clip['caption']}")
    return hashlib.sha256(raw.encode()).hexdigest()[:24]


def encode_dataset(args, clips, torch):
    """GPU-encode subset, latent-cache hits skip VAE/text entirely."""
    from diffusers import WanPipeline

    args.cache_dir.mkdir(parents=True, exist_ok=True)
    encoded, missing = [], []
    for clip in clips:
        cache = args.cache_dir / f"{_cache_key(args, clip)}.pt"
        if cache.is_file():
            try:
                item = torch.load(cache, map_location="cpu",
                                  weights_only=False)
                encoded.append(item)
                print(f"cache hit {clip['video'].name}", flush=True)
                continue
            except Exception as exc:  # corrupt cache: re-encode
                print(f"cache unreadable {cache.name}: {exc}", flush=True)
        missing.append((clip, cache))

    weights = ensure_weights(args)
    if not missing:
        # All cached: load transformer only, skip VAE/text weights.
        from diffusers import WanTransformer3DModel
        with heartbeat("loading transformer only (all latents cached)"):
            transformer = WanTransformer3DModel.from_pretrained(
                str(weights), subfolder="transformer",
                torch_dtype=torch.float16)
        return transformer, encoded

    with heartbeat(f"loading WanPipeline from {weights}"):
        pipe = WanPipeline.from_pretrained(
            str(weights), torch_dtype=torch.float16)
    device = "cuda"
    vae, transformer = pipe.vae, pipe.transformer
    # GPU encode: Version 8 left text encoder on CPU (slow). Move both.
    vae.to(device, torch.float16)
    if getattr(pipe, "text_encoder", None) is not None:
        pipe.text_encoder.to(device, torch.float16)
    if args.vae_tiling and hasattr(vae, "enable_tiling"):
        vae.enable_tiling()  # slow; only when forced / OOM retry
    if hasattr(vae, "enable_slicing"):
        vae.enable_slicing()
    cfg = vae.config
    scaling = getattr(cfg, "scaling_factor", 1.0)
    mean = getattr(cfg, "latents_mean", None)
    std = getattr(cfg, "latents_std", None)

    def encode_one(clip):
        frames = load_video_frames(
            clip["video"], args.width, args.height, args.frames)
        video = torch.from_numpy(frames).permute(3, 0, 1, 2)
        video = video.unsqueeze(0).to(device, torch.float16)
        video = video / 127.5 - 1.0
        with torch.no_grad():
            latent = vae.encode(video).latent_dist.sample()
            if mean is not None and std is not None:
                m = torch.tensor(mean, device=device,
                                 dtype=latent.dtype).view(1,-1,1,1,1)
                sd = torch.tensor(std, device=device,
                                  dtype=latent.dtype).view(1,-1,1,1,1)
                latent = (latent - m) / sd
            elif isinstance(scaling, (list, tuple)):
                sc = torch.tensor(scaling, device=device,
                                  dtype=latent.dtype).view(1,-1,1,1,1)
                latent = latent * sc
            else:
                latent = latent * float(scaling)
            embeds = encode_prompt(pipe, clip["caption"], torch)
        return {"name": clip["video"].name,
                "latent": latent[0].cpu(), "embeds": embeds.cpu()}

    with heartbeat(f"encoding {len(missing)} clips GPU VAE+text "
                   f"({len(encoded)} cached)"):
        for clip, cache in missing:
            t0 = time.time()
            try:
                item = encode_one(clip)
            except torch.cuda.OutOfMemoryError:
                print("VAE OOM: retry once with tiling", flush=True)
                torch.cuda.empty_cache()
                if hasattr(vae, "enable_tiling"):
                    vae.enable_tiling()
                item = encode_one(clip)
            torch.save(item, cache)  # cache before training starts
            encoded.append(item)
            print(f"encoded {clip['video'].name} "
                  f"{tuple(item['latent'].shape)} "
                  f"{time.time()-t0:.1f}s cached={cache.name}",
                  flush=True)
    pipe.vae = pipe.text_encoder = pipe.tokenizer = None
    del vae
    torch.cuda.empty_cache()
    return transformer, encoded


def encode_prompt(pipe, caption: str, torch):
    """pipe.encode_prompt across diffusers versions, introspected."""
    if hasattr(pipe, "encode_prompt"):
        try:
            out = pipe.encode_prompt(
                prompt=caption, negative_prompt=None,
                do_classifier_free_guidance=False,
                num_videos_per_prompt=1, device="cuda")
        except TypeError:
            out = pipe.encode_prompt(caption, device="cuda")
        embeds = out[0] if isinstance(out, (tuple, list)) else out
        return embeds[0] if embeds.dim() == 3 else embeds
    raise SystemExit(
        "This diffusers WanPipeline has no encode_prompt; upgrade "
        "diffusers on Kaggle (pip install -U 'diffusers>=0.35') and "
        "retry the smoke. Not training blind.")


def attach_lora(transformer, rank: int, torch):
    try:
        from peft import LoraConfig, get_peft_model
    except ImportError as exc:
        raise SystemExit(
            "peft missing. On Kaggle: pip install -U 'peft>=0.12'") from exc
    names = [n for n, _ in transformer.named_modules()]
    matched = [n for n in names
               if any(n == s or n.endswith("." + s)
                      for s in LORA_TARGET_SUFFIXES)]
    if not matched:
        sample = "\n  ".join(names[:40])
        raise SystemExit(
            "No LoRA target modules matched suffixes "
            f"{LORA_TARGET_SUFFIXES}. Real module names start with:\n  "
            f"{sample}\nUpdate LORA_TARGET_SUFFIXES; not training blind.")
    print(f"LoRA targets matched: {len(matched)} modules", flush=True)
    for param in transformer.parameters():
        param.requires_grad_(False)
    config = LoraConfig(
        r=rank, lora_alpha=rank, lora_dropout=0.0, bias="none",
        target_modules=LORA_TARGET_SUFFIXES)
    model = get_peft_model(transformer, config)
    trainable = sum(p.numel() for p in model.parameters()
                    if p.requires_grad)
    print(f"Trainable LoRA parameters: {trainable:,}", flush=True)
    if trainable == 0:
        raise SystemExit("LoRA attached but 0 trainable parameters.")
    return model


def newest_checkpoint(output_dir: Path) -> Path | None:
    if not output_dir.is_dir():
        return None
    ckpts = sorted(output_dir.glob("checkpoint-*"))
    return ckpts[-1] if ckpts else None


def save_checkpoint(model, optimizer, step: int, args, torch) -> Path:
    dest = args.output_dir / f"checkpoint-{step:06d}"
    dest.mkdir(parents=True, exist_ok=True)
    with heartbeat(f"saving checkpoint step {step}"):
        model.save_pretrained(str(dest))  # peft adapter only, small
        torch.save({
            "step": step,
            "optimizer": optimizer.state_dict(),
            "torch_rng": torch.get_rng_state(),
            "rank": args.rank, "lr": args.lr,
            "dataset": str(args.dataset),
        }, dest / "training_state.pt")
        (dest / "checkpoint.json").write_text(json.dumps({
            "step": step, "rank": args.rank, "lr": args.lr,
            "dataset": str(args.dataset),
            "base_repo": args.model_repo,
            "trigger": TRIGGER,
        }, indent=2) + "\n", encoding="utf-8")
    # Keep last 3 checkpoints (saved /kaggle/working space is finite).
    ckpts = sorted(args.output_dir.glob("checkpoint-*"))
    for old in ckpts[:-3]:
        shutil.rmtree(old, ignore_errors=True)
    print(f"Checkpoint saved: {dest}", flush=True)
    return dest


def resume_if_requested(model, optimizer, args, torch) -> int:
    if not args.resume:
        return 0
    ckpt = (newest_checkpoint(args.output_dir)
            if args.resume == "auto" else Path(args.resume))
    if ckpt is None or not ckpt.is_dir():
        print("Resume requested but no checkpoint found; starting fresh.",
              flush=True)
        return 0
    from peft import set_peft_model_state_dict
    from safetensors.torch import load_file
    adapter = ckpt / "adapter_model.safetensors"
    if not adapter.is_file():
        raise SystemExit(f"Checkpoint adapter missing: {adapter}")
    set_peft_model_state_dict(model, load_file(str(adapter)))
    state = torch.load(ckpt / "training_state.pt",
                       map_location="cpu", weights_only=False)
    optimizer.load_state_dict(state["optimizer"])
    torch.set_rng_state(state["torch_rng"])
    print(f"Resumed from {ckpt} at step {state['step']}", flush=True)
    return int(state["step"])


def train(args: argparse.Namespace, clips: list[dict]) -> None:

    # torchao guard: ALWAYS force-uninstall before diffusers/peft (clean import still breaks peft);
    # uninstall it before diffusers loads (scripts/_runtime.py).
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from _runtime import ensure_ftfy, torchao_guard
    print("torchao:", torchao_guard(), flush=True)
    print("ftfy:",ensure_ftfy(),flush=True)
    try:
        import torch
    except ImportError as exc:
        raise SystemExit(
            "PyTorch missing. Run --run only in a Kaggle GPU session "
            "(T4 x2).") from exc
    if not torch.cuda.is_available():
        raise SystemExit(
            "CUDA GPU not available. Enable Kaggle GPU T4 x2 first.")
    try:
        import diffusers  # noqa: F401
        import peft  # noqa: F401
    except ImportError as exc:
        raise SystemExit(
            "diffusers/peft missing. On Kaggle: pip install -U "
            "'diffusers>=0.35' 'peft>=0.12' transformers accelerate "
            "imageio imageio-ffmpeg") from exc

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    transformer, encoded = encode_dataset(args, clips, torch)
    transformer.to("cuda", torch.float16)
    if hasattr(transformer, "enable_gradient_checkpointing"):
        transformer.enable_gradient_checkpointing()
    model = attach_lora(transformer, args.rank, torch)
    model.train()
    # LoRA params in fp32 for stable AdamW on T4 (base stays fp16).
    for param in model.parameters():
        if param.requires_grad:
            param.data = param.data.float()
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=args.lr, betas=(0.9, 0.99), weight_decay=0.01, eps=1e-8)
    step = resume_if_requested(model, optimizer, args, torch)

    print(f"Training {args.max_steps} optimizer steps "
          f"(grad-accum {args.grad_accum}, {len(encoded)} clips). "
          "Smoke first if this is the first run.", flush=True)
    t0 = time.time()
    micro = 0
    order = list(range(len(encoded)))
    while step < args.max_steps:
        random.shuffle(order)
        for idx in order:
            if step >= args.max_steps:
                break
            item = encoded[idx]
            latent = item["latent"].unsqueeze(0).to("cuda", torch.float16)
            embeds = item["embeds"].unsqueeze(0).to("cuda", torch.float16)
            noise = torch.randn_like(latent)
            sigma = torch.sigmoid(torch.randn(1, device="cuda"))
            view = sigma.view(1, 1, 1, 1, 1).to(latent.dtype)
            noisy = (1 - view) * latent + view * noise
            target = (noise - latent).float()
            timestep = (sigma * 1000).to(torch.float16)
            try:
                out = model(hidden_states=noisy, timestep=timestep,
                            encoder_hidden_states=embeds,
                            return_dict=False)
            except TypeError as exc:
                raise SystemExit(
                    "Transformer forward signature mismatch in this "
                    f"diffusers build: {exc}\nInspect "
                    "WanTransformer3DModel.forward on Kaggle and patch "
                    "train_lora.py; not training blind.") from exc
            pred = out[0] if isinstance(out, (tuple, list)) else out.sample
            loss = torch.nn.functional.mse_loss(pred.float(), target)
            (loss / args.grad_accum).backward()
            micro += 1
            if micro % args.grad_accum == 0:
                torch.nn.utils.clip_grad_norm_(
                    [p for p in model.parameters() if p.requires_grad], 1.0)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                step += 1
                print(f"step {step}/{args.max_steps} "
                      f"loss {loss.item():.5f} "
                      f"({(time.time() - t0) / 60:.1f} min elapsed)",
                      flush=True)
                if step % args.save_every == 0 or step == args.max_steps:
                    save_checkpoint(model, optimizer, step, args, torch)
    # Final adapter at output root for easy loading.
    model.save_pretrained(str(args.output_dir))
    print(f"LoRA training done: {step} steps in "
          f"{(time.time() - t0) / 60:.1f} min. Adapter: "
          f"{args.output_dir}. Next: eval on unseen clips "
          "(scripts/eval_report.py), score vs STYLE_TARGET.md, log GPU "
          "minutes, stop the session (idle GPU burns quota).",
          flush=True)


def main() -> int:
    args = resolve_args(parse_args())
    try:
        if args.max_steps < 1 or args.grad_accum < 1 or args.save_every < 1:
            raise SystemExit("--max-steps/--grad-accum/--save-every >= 1")
        if args.max_clips < 0:
            raise SystemExit("--max-clips >= 0")
        clips = scan_dataset(args.dataset)
        if args.max_clips:
            clips = clips[:args.max_clips]  # subset BEFORE encoding
        print_plan(args, clips)
        if args.run:
            train(args, clips)
        return 0
    except BaseException:
        tb = traceback.format_exc()
        # Full traceback to committed output; Kaggle log truncates.
        for dest in {args.error_file,
                     args.output_dir / "lora_error.txt"}:
            try:
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_text(tb, encoding="utf-8")
                print(f"FULL TRACEBACK: {dest}", flush=True)
            except Exception as exc:
                print(f"could not write {dest}: {exc}", flush=True)
        print("--- traceback tail (full in lora_error.txt) ---",
              flush=True)
        print("\n".join(tb.splitlines()[-80:]), flush=True)
        return 1


if __name__ == "__main__":
    sys.exit(main())
