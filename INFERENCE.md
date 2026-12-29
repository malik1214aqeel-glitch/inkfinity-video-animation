# Inkfinity AniConvert — Inference Instructions

I run this on Kaggle GPU T4 x2 (16GB each). Base weights are ephemeral
in `/tmp/models` (FastWan alone is 29.2GB > 21.0GB `/kaggle/working`);
adapter, outputs, and reports persist in `/kaggle/working`. Never log
out of Kaggle; stop the GPU session when done (idle burns quota).

## Setup (once per session)

```bash
pip install -q "diffusers>=0.35" transformers accelerate huggingface_hub imageio imageio-ffmpeg "peft>=0.12" ftfy
pip uninstall -y torchao   # ALWAYS force-uninstall: clean-importing torchao still breaks peft; never reinstall
```
Entrypoints also ALWAYS force-uninstall torchao before importing
diffusers (`scripts/_runtime.py`, disable with `--no-torchao-fix`).

## 1. Evaluate adapter (unseen prompts)

```bash
python3 scripts/eval_lora.py --run --count 4 \
  --adapter /kaggle/working/lora_round1 --output-dir /kaggle/working/eval_lora
```
Outputs clips, `contact_sheet.jpg`, `eval_manifest.json`. Add
`--base-too` for no-adapter A/B. Score by eye vs `STYLE_TARGET.md`.

## 2. Convert a video (visuals only, audio preserved)

```bash
python3 scripts/vace_convert.py --run \
  --input-video /kaggle/working/source.mp4 \
  --output /kaggle/working/output/vace_convert.mp4 \
  --adapter /kaggle/working/lora_round1 --adapter-required
```
Original audio stream is copied untouched (`ffmpeg -c:a copy`); no
voice/music is generated or edited. Without `--adapter-required`, an
incompatible adapter is reported exactly in `vace_report.json` and base
VACE conversion continues, clearly labelled. Longer videos: split into
33–49-frame chunks with 1–2s overlap, convert, stitch, mux full
original audio once at the end.

## 3. Package

Notebook `STAGE="combined"` (default) runs dataset merge ->
train/copy adapter -> eval -> round2 -> VACE -> package in one
commit, searching `/kaggle/input` + `/kaggle/working` regardless of
attached input version. VACE uses `Wan-AI/Wan2.1-VACE-1.3B-diffusers`
(official, `model_index.json`); the non-diffusers repo cannot load
`WanVACEPipeline` and is never a fallback. `STAGE="package"` copies adapter (no base weights/checkpoints/
latent cache), `MODEL_CARD.md`, `INFERENCE.md`, eval manifest/contact
sheet, and VACE report/clip into `/kaggle/working/inkfinity_package`
with `package_manifest.json`. Commit the Kaggle version so outputs
persist. Push code/docs to GitHub; never weights, datasets, or secrets.

## Troubleshooting

- Full traceback: `/kaggle/working/eval_error.txt` / `vace_error.txt`.
- CUDA OOM: keep CPU offload + VAE tiling/slicing (built in), drop to
  `--frames 33`. Never `pipe.to("cuda")` on T4.
- Adapter incompatible: read exact error in `vace_report.json`; retrain
  `scripts/train_lora.py` against VACE weights (`--model-repo`).
