# Pretrained Models — Fast Route

Sir's instruction: use already-trained models for fast work. I am not training a
video model from scratch. I take a strong pretrained conversion base, generate
teacher pairs fast with a distilled model, and train only a small style LoRA
for my one target style. That is how 30 GPU hours becomes a product instead of
a research project.

Specialization rule (see `SPECIALIZATION.md`): the final model has one job only — convert input video into this single animation style, trained in repeated rounds. Pretrained models below are starting bases/teachers only; none of their general or multi-style ability is part of the product.

Target style (locked in `STYLE_TARGET.md`): vertical 2.5D painterly
stop-motion / clay-puppet miniature diorama, matte gouache texture, no hard
outlines, muted moss/olive/fog-grey palette, mustard-ochre accent, overcast
fog, elongated characters with huge dark eyes, cinematic aerial/close-up
scale contrast, hard cuts.

## Fast-Work Architecture

```text
Upload real video
  -> ~1B director model: scene cuts, character lock, keyframes, instructions, QC
  -> Wan2.1-VACE-1.3B (pretrained video-to-video editing base)
       + depth / pose / edge control from source video
       + my small inkfinity_anim style LoRA (only thing I train)
  -> deflicker, upscale, stitch chunks, restore original audio
  -> finished animation

FastWan2.1 (3-step distilled) = teacher/dataset generation + fast previews
```

Why this is fast:

- VACE already knows video-to-video editing, reference-to-video, and
  depth/pose control. I do not teach conversion; I only teach style.
- FastWan generates a 61-frame 448x832 clip in about 57 seconds on a Kaggle
  T4 (model-card measurement), so teacher pairs and previews are cheap.
- A LoRA is tens of MB, trains in hours at 480p-class buckets, and can be
  versioned/rolled back without touching the base model.

## Candidate Table

| Model | Hugging Face ID | License | Role in this project | Decision |
| --- | --- | --- | --- | --- |
| Wan2.1-VACE-1.3B (Diffusers) | `Wan-AI/Wan2.1-VACE-1.3B-diffusers` | Apache-2.0 | **Conversion base.** Official Diffusers-format repo with `model_index.json`; video-to-video editing, reference-to-video, depth/pose control, 480p, 81 frames. Fits T4 16GB class. Non-diffusers `Wan-AI/Wan2.1-VACE-1.3B` has no `model_index.json`, cannot load `WanVACEPipeline`, never a fallback. | **USE — main base** |
| FastWan2.1-T2V-1.3B | `FastVideo/FastWan2.1-T2V-1.3B-Diffusers` | Apache-2.0 | **Teacher + previews.** 3-step distilled Wan; fast style clips for dataset pairs and iteration. ~57s per 61-frame 448x832 clip on Kaggle T4 (model card). | **USE — teacher/preview** |
| Softbox-1.3B LoRA | `saideep77811/Softbox-1.3B` | Apache-2.0 | Bright clean 3D-animation LoRA for Wan2.1 1.3B. **Not the target style.** Useful only to smoke-test LoRA loading/inference plumbing on T4. | **BENCHMARK ONLY** |
| Wan2.1 anime LoRA | `anyze/wan2.1-anime-lora` | CC BY-NC 4.0 | Anime style; non-commercial license. | **AVOID — cannot sell output/model** |
| LTX claymation LoRA | (exact repo not verified) | **Not verified** | Claymation look is close in family to target style, but license was not verified in our check. | **VERIFY BEFORE ANY USE** |

License rule: Apache-2.0 bases are safe for a sellable Inkfinity product.
Anything CC BY-NC or unverified stays out of the commercial pipeline, no
exceptions. Re-check the model card license at download time and record it in
the dataset `RIGHTS.md`.

## What I Train (and What I Do Not)

Train only:

1. `inkfinity_anim` style LoRA/control adapter on Wan2.1 1.3B-class base,
   from lawful paired clips (see `DATASET_PLAN.md`), trigger word
   `inkfinity_anim`, same style descriptors in every caption. Trained in
   repeated rounds within the 30 GPU hours: train → eval on unseen clips
   → fix dataset → train again.
2. Director prompts/schema tuning for the ~1B instruction model (no weight
   training needed for prototype; prompt + JSON contract in `director/`).
   The director only plans/QCs this one conversion style.

Do not train:

- No second style, mode, or general animation capability. One job only.
- No base video model from scratch.
- No full fine-tune of VACE in round 1; LoRA first, measure, then decide.
- No training on the reference reel or any creator's content.

## Kaggle Fit — Verified 2026-12-28

Notebook https://www.kaggle.com/code/malik0963/inkfinity-video-animation,
GPU T4 x2 15360 MiB each, quota initially 30h, session ~32 min then
stopped, login preserved. Clone/install OK. Quick Save version
"Inkfinity AniConvert smoke". FastWan smoke: **206.8s**,
`/kaggle/working/output/pretrained_smoke.mp4`, 150264 bytes, 448x832,
49 frames, 16fps, 3.0625s.

Proven fixes (now in smoke script, notebook, training runner):

1. `huggingface-cli` deprecated → `huggingface_hub.snapshot_download`.
2. FastWan weights 29.2GB exceed 21.0GB `/kaggle/working` → weights to
   ephemeral `/tmp/models`; outputs/checkpoint metadata in
   `/kaggle/working`; re-download weights each session.
3. `pipe.to("cuda")` CUDA-OOM → `enable_model_cpu_offload()` + VAE
   tiling/slicing.

- ~30 GPU hours/week, 12h max session, ~29GB RAM.
- Keep best 2–3 checkpoints in `/kaggle/working`.
- Smoke: `scripts/pretrained_smoke.py` (dry-run default, `--run` Kaggle
  only, `--download-dir /tmp/models`) or the Kaggle notebook.

## Smoke Order on Kaggle

1. ~~FastWan text-to-video smoke~~ DONE 2026-12-28: 49 frames, 448x832,
   206.8s, 150264 bytes. Next: visual scoring of its frames against
   `STYLE_TARGET.md` before any style claim.
2. VACE conversion smoke: one short own/licensed source clip, 33–49 frames,
   480p-class, style prompt + control. Proves the actual product path.
3. Optional Softbox LoRA load test only if LoRA plumbing needs proving before
   my own LoRA exists. Never ship Softbox style as the product style.
4. Only then: dataset round 1 (teacher pairs, lawful, validated), LoRA
   training round 1,
   evaluation on unseen clips, dataset fixes, and round 2 — same single
   style every round.

— Inkfinity
