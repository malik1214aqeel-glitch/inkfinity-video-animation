#!/usr/bin/env python3
"""Kaggle runner for Inkfinity AniConvert Wan2.1 1.3B style LoRA training.

Paste into a Kaggle notebook cell or run as a script in a Kaggle session
with GPU accelerator enabled (T4 x2) and Internet enabled.

SAFETY DEFAULTS:
- ALLOW_DOWNLOADS = False  -> nothing is downloaded, cloned, or installed.
- RUN_TRAINING = False     -> environment check and plan print only.
Flip each flag deliberately, one stage at a time:
  Stage 1: run as-is. Verify GPU/RAM/disk and read the quota rules.
  Stage 2: ALLOW_DOWNLOADS = True. Fetch trainer + Wan2.1 1.3B weights.
  Stage 3: SMOKE_TEST = True, RUN_TRAINING = True. Tiny subset run;
           prove checkpoint save + resume before real training.
  Stage 4: SMOKE_TEST = False. Real round-1 training.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

# ----------------------------- FLAGS -----------------------------
ALLOW_DOWNLOADS = False   # clone/install/download weights only when True
RUN_TRAINING = False      # start trainer only when True
SMOKE_TEST = True         # tiny subset first; never skip this
# -----------------------------------------------------------------

WORKING = Path("/kaggle/working")
DATASET_DIR = WORKING / "dataset" / "train"
# Weights are ephemeral: FastWan alone is 29.2GB, exceeding the 21.0GB
# /kaggle/working (verified 2026-12-28 smoke). Download to /tmp/models
# each session; only outputs/checkpoints/metadata persist in WORKING.
MODEL_DIR = Path("/tmp/models/Wan2.1-T2V-1.3B")
OUTPUT_DIR = WORKING / "output" / "inkfinity_anim_lora"
CONFIG_PATH = WORKING / "configs" / "wan_lora_config.toml"
TRAINER_DIR = WORKING / "diffusion-pipe"
WAN_HF_REPO = "Wan-AI/Wan2.1-T2V-1.3B"
TRAINER_REPO = "https://github.com/tdrussell/diffusion-pipe"

QUOTA_RULES = """
QUOTA-SAVING RULES (30 GPU hours total, ~12h max session):
1. Never start a long run before smoke test + checkpoint/resume is proven.
2. Checkpoint at least every 30 minutes; keep only best 3 checkpoints
   (saved working space is ~20GB).
3. Validate dataset manifest BEFORE training; bad data burns quota.
4. One variable per run: dataset, rank, lr, or steps - never all at once.
5. Log GPU hours per run in the eval report. Reserve 3h for failures.
6. Stop the session when training ends; idle GPU still burns quota.
7. Weights go to ephemeral /tmp/models (29.2GB FastWan exceeds 21.0GB
   /kaggle/working); re-download per session with
   huggingface_hub.snapshot_download (huggingface-cli is deprecated).
   Keep outputs/checkpoints/metadata in /kaggle/working. For inference,
   pipe.to("cuda") OOMs on T4: use enable_model_cpu_offload() + VAE
   tiling/slicing (see scripts/pretrained_smoke.py).
"""


def run(cmd: list[str], check: bool = True) -> subprocess.CompletedProcess:
    print("+", " ".join(cmd))
    return subprocess.run(cmd, check=check, text=True)


def environment_check() -> None:
    print("=" * 60)
    print("ENVIRONMENT CHECK")
    print("=" * 60)
    print(f"Python: {sys.version.split()[0]}")
    print(f"Working dir: {WORKING} (exists={WORKING.exists()})")

    if shutil.which("nvidia-smi"):
        run(["nvidia-smi", "--query-gpu=name,memory.total,memory.used",
             "--format=csv"], check=False)
    else:
        print("WARNING: nvidia-smi not found. Enable GPU accelerator (T4 x2).")

    try:
        import torch
        print(f"PyTorch: {torch.__version__}, CUDA available: {torch.cuda.is_available()}")
        for i in range(torch.cuda.device_count()):
            props = torch.cuda.get_device_properties(i)
            print(f"  GPU {i}: {props.name}, {props.total_memory / 1e9:.1f} GB VRAM")
    except ImportError:
        print("PyTorch not importable yet (normal before install stage).")

    meminfo = Path("/proc/meminfo")
    if meminfo.exists():
        for line in meminfo.read_text().splitlines()[:2]:
            print(line.strip())

    if WORKING.exists():
        usage = shutil.disk_usage(WORKING)
        print(f"Disk: {usage.free / 1e9:.1f} GB free of {usage.total / 1e9:.1f} GB")

    print(f"Dataset dir: {DATASET_DIR} (exists={DATASET_DIR.exists()})")
    print(f"Model dir:   {MODEL_DIR} (exists={MODEL_DIR.exists()})")
    print(f"Config:      {CONFIG_PATH} (exists={CONFIG_PATH.exists()})")
    print(QUOTA_RULES)


def download_stage() -> None:
    if not ALLOW_DOWNLOADS:
        print("ALLOW_DOWNLOADS=False: skipping clone/install/download stage.")
        return
    WORKING.mkdir(parents=True, exist_ok=True)
    if not TRAINER_DIR.exists():
        run(["git", "clone", "--recurse-submodules", TRAINER_REPO, str(TRAINER_DIR)])
    run([sys.executable, "-m", "pip", "install", "-q",
         "-r", str(TRAINER_DIR / "requirements.txt")])
    run([sys.executable, "-m", "pip", "install", "-q", "huggingface_hub"])
    # huggingface-cli is deprecated; snapshot_download to /tmp/models.
    from huggingface_hub import snapshot_download
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    snapshot_download(repo_id=WAN_HF_REPO, local_dir=str(MODEL_DIR))
    print(f"Download stage complete: {MODEL_DIR} (ephemeral /tmp; "
          "re-download next session, outputs persist in /kaggle/working).")


def latest_checkpoint() -> Path | None:
    if not OUTPUT_DIR.exists():
        return None
    checkpoints = sorted(
        OUTPUT_DIR.rglob("*.safetensors"),
        key=lambda p: p.stat().st_mtime,
    )
    return checkpoints[-1] if checkpoints else None


def training_stage() -> None:
    if not RUN_TRAINING:
        print("RUN_TRAINING=False: training not started. Plan only.")
        print(f"  Smoke test mode: {SMOKE_TEST}")
        print(f"  Config: {CONFIG_PATH}")
        print(f"  Output: {OUTPUT_DIR}")
        return

    if not DATASET_DIR.exists():
        raise SystemExit(f"Dataset missing: {DATASET_DIR}. Upload pairs first.")
    if not MODEL_DIR.exists():
        raise SystemExit(f"Model missing: {MODEL_DIR}. Run download stage first.")
    if not CONFIG_PATH.exists():
        raise SystemExit(f"Config missing: {CONFIG_PATH}. Upload configs/ first.")

    resume = latest_checkpoint()
    if resume:
        print(f"Resuming from latest checkpoint: {resume}")
    else:
        print("No checkpoint found; starting fresh.")

    if SMOKE_TEST:
        print("SMOKE TEST: point dataset config at 20-50 clips, few hundred")
        print("steps max. Success = checkpoint saves, session restart resumes.")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    env.setdefault("CUDA_VISIBLE_DEVICES", "0")  # one T4 first; prove stability
    cmd = [
        sys.executable, str(TRAINER_DIR / "train.py"),
        "--config", str(CONFIG_PATH),
    ]
    print("+", " ".join(cmd))
    result = subprocess.run(cmd, env=env, text=True)
    if result.returncode != 0:
        raise SystemExit(
            f"Trainer exited {result.returncode}. Check latest checkpoint "
            f"before retrying; do not burn quota on blind retries."
        )
    print(f"Training finished. Latest checkpoint: {latest_checkpoint()}")


def main() -> None:
    environment_check()
    download_stage()
    training_stage()
    print("Done. Log GPU hours used + run scripts/eval_report.py next.")


if __name__ == "__main__":
    main()
