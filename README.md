# Inkfinity AniConvert — Specialized Video-to-Animation Model

I am Aqeel Hussain, a senior software engineer with 4 years of experience building AI, data, and backend systems. This is my Inkfinity project to train a specialized video-to-animation model that converts real video into one consistent animation style, instead of trying to build a general video model that does everything poorly.

The style target merges both reference reels as one family (Sir correction 2026-12-28): [@tudormorari.ai](https://www.instagram.com/reel/DhVFDyPIQq2/) matte gouache miniature feel + [@nexus.techai](https://www.instagram.com/reel/DhbEoQftIZL/) detailed 2D storybook illustration. References only, never training data, no copied characters/scenes/text. Locked in `STYLE_TARGET.md`: detailed 2D painterly storybook, fine ink contours, detailed fur/wool, emotional animal/human close-ups, flock/crowd, fog muted winter palette, mustard accent, cinematic poster composition. Visual conversion only; source voice/music preserved untouched.

## Specialization Rule — One Job Only

My rule for this product, in my own words: make it specialized only on this animation style for video-to-animation, so it becomes easy for the model because it will have only one job, which it gets trained on multiple times.

That means:

- **One job:** real video in, this single merged painterly storybook style out. Nothing else.
- **No multi-style support:** no anime mode, no Pixar/3D mode, no cartoon mode, no general animation modes. A second style would be a separate specialized model, never a mode in this one.
- **Pretrained models are only the starting base/teacher.** The product is my `inkfinity_anim` LoRA/control adapter trained on top of them for this one conversion.
- **Trained multiple times:** train → evaluate on unseen clips → fix the dataset → train again, in repeated rounds inside the 30 GPU hours.
- **Every caption** uses the trigger `inkfinity_anim` with the same style descriptors, and the dataset rejects off-style clips before training.
- **The ~1B director** only plans and QCs this one conversion style.

Full rule: `SPECIALIZATION.md`.

Fast route: I use already-trained models instead of training from scratch. Pretrained **Wan2.1-VACE-1.3B** (Apache-2.0) is the video-to-video conversion base, **FastWan2.1-T2V-1.3B** (Apache-2.0, 3-step distilled) generates teacher/preview clips fast, and I train only a small `inkfinity_anim` style LoRA. Full candidate table and license decisions: `PRETRAINED_MODELS.md`.

## Goal

Build a practical, sellable pipeline:

```text
Upload real video
  -> ~1B vision-language director analyzes scenes, characters, motion, keyframes
  -> depth / pose / edge controls lock structure and movement
  -> Wan2.1-VACE-1.3B (pretrained conversion base) + my style LoRA
  -> FastWan2.1 teacher clips for dataset generation and fast previews
  -> deflicker, upscale, stitch, restore original audio
  -> download finished animation
```

The business value is specialization. A general model must handle every prompt, style, camera move, and subject. My model only has to do one job well, and it gets trained on that job multiple times: real video in, this one animation style out, with stable faces, clothes, background, and motion. That is how a 1.3B model can become useful without pretending to beat MiniMax H3 or Kling at everything. I will not dilute it with extra styles or modes; see `SPECIALIZATION.md`.

## Architecture

### 1. Director model (~1B vision-language model)

The director is the brain, not the painter. It does not generate the animation frames. It:

- detects scene cuts and chunk boundaries
- describes characters, clothes, objects, background, lighting, and camera movement
- selects keyframes for style locking
- writes the per-chunk style instruction for the video model
- flags risky frames: fast motion, occluded faces, hands, text, hard cuts
- runs QC on output chunks and marks retakes

The director has the same one-job scope as the video model: it only plans and QCs this single conversion style. It never chooses a style, because there is only one.

Candidate class: Qwen3.5 0.8B, InternVL 1B, SmolVLM2, or Qwen3-VL 2B if quality needs the extra size. The JSON contract lives in `director/`.

### 2. Specialized video model (pretrained VACE/FastWan + style LoRA)

I do not train a base model. **Wan2.1-VACE-1.3B** already does video-to-video editing with depth/pose control at 480p/81 frames, and **FastWan2.1-T2V-1.3B** generates teacher clips in 3 distilled steps (about 57s per 61-frame 448x832 clip on Kaggle T4 per its model card). Both are Apache-2.0, so the product can be sold. I train only a small style LoRA, so training fits the GPU budget and the style can be versioned, compared, and rolled back. See `PRETRAINED_MODELS.md` for the full candidate table, including models I avoid for license reasons.

Starting point: `configs/wan_lora_config.toml` and `configs/dataset.toml` for diffusion-pipe style training. Paths in those files must be adjusted on Kaggle before the first run.

### 3. Structure controls

Style alone drifts. Depth, pose, and edge maps from the source video lock body position, camera movement, and scene layout while the LoRA changes the rendering style. Control strength is a tuning knob: too low and identity drifts, too high and the output stays too close to real video.

### 4. Finishing

- temporal deflicker / EbSynth-style propagation where needed
- upscale after style conversion, not before, to save GPU
- stitch chunks with 1–2 second overlaps
- restore original audio exactly; never regenerate dialogue

## 30-GPU-Hour Allocation Plan

I have 30 hours of max GPU. I will spend them like an engineer, not like a gambler. Every hour must produce a checkpoint, a dataset, or a measured decision.

Fast pretrained route — pretrained bases do the heavy lifting, so more hours go to style quality and evaluation, fewer to proving infrastructure:

| Phase | Hours | Output |
| --- | ---: | --- |
| Pretrained smoke (FastWan + VACE) | 1 | Both bases download, fit T4, generate/convert one 33–49 frame vertical clip each |
| Teacher dataset generation (FastWan) | 4 | Paired source → animation clips generated fast and filtered |
| Style LoRA training round 1 | 8 | First `inkfinity_anim` LoRA at 480p-class buckets, checkpoints every N steps. Same one job, first pass. |
| Evaluation + retakes | 3 | Held-out test clips scored, failure modes listed |
| Style LoRA round 2 + control tuning | 8 | Same one job, trained again after dataset fixes from round-1 failures; depth/pose control strength tuned |
| Final evaluation + packaging | 3 | Golden-set scoring, inference timing, sellable pipeline export |
| Reserve | 3 | Failed runs, quota surprises, final export test |
| **Total** | **30** | |

Rules:

- No training run starts without a validated dataset manifest.
- No run exceeds one Kaggle session without checkpoint/resume proven.
- Every run logs: dataset version, config, steps, loss, sample outputs, GPU hours used.
- If round 1 fails the success criteria badly, I fix data before burning round 2 hours.
- Every round trains the same single conversion. No round may add a style, mode, or general capability; off-style dataset clips are rejected before training, and every caption carries `inkfinity_anim` plus the same style descriptors.

## Verified Kaggle Smoke — 2026-12-28

Notebook: https://www.kaggle.com/code/malik0963/inkfinity-video-animation
GPU T4 x2, 15360 MiB each; quota initially 30h; session ~32 min, then
stopped; login preserved (never log out). Clone/install OK. Quick Save
version: "Inkfinity AniConvert smoke".

Result: FastWan smoke succeeded in **206.8s** —
`/kaggle/working/output/pretrained_smoke.mp4`, **150264 bytes, 448x832,
49 frames, 16fps, 3.0625s**.

Three fixes proven on Kaggle and now baked into
`scripts/pretrained_smoke.py`, the notebook, and `kaggle/kaggle_train.py`:

1. `huggingface-cli` is deprecated — use
   `huggingface_hub.snapshot_download`.
2. FastWan weights are **29.2GB**, exceeding the **21.0GB**
   `/kaggle/working` — download weights to ephemeral `/tmp/models`;
   keep only outputs and checkpoint metadata in `/kaggle/working`.
3. `pipe.to("cuda")` CUDA-OOMs on T4 — use
   `enable_model_cpu_offload()` plus VAE tiling/slicing.

This proves pipeline/GPU fit only, not style quality. The one-style
specialization rule is unchanged: one job, trained multiple times.

### Committed rerun + visual score 6/10 — 2026-12-28

Quick Save had saved notebook text only, not the mp4, so the smoke was
rerun as a committed version. Version 3 commit failed with
`CellTimeoutError` (Kaggle IOPub silent >4s during the silent weight
download); heartbeat print+flush every 2s in install/download/smoke
cells fixed it. Version 4, "Inkfinity AniConvert smoke committed",
succeeded in **377.2s**; committed Output has **55 files** including
`frame_start/middle/end.jpg` and `pretrained_smoke.mp4`
(448x832, 49 frames, 3.0625s). Quota: 00:32/30h before the rerun, the
two commits added ~9.5 min, total roughly **41–42 min of 30h used**.

Visual score vs `STYLE_TARGET.md`: **6/10**.

- Right: small clay-puppet character centered in a vertical miniature
  diorama; sculpted tree, stone wall, grass and path; huge dark glossy
  eyes; mustard/orange scarf; olive robe; no hard outlines; consistent
  identity and object scale; slight movement; no obvious morphing or
  flicker across the 3 sampled frames.
- Wrong: bright saturated green and clear blue sky instead of muted
  moss/fog-grey; no overcast fog; smooth polished 3D clay instead of
  matte gouache; chibi round head instead of elongated proportions.

Training must fix exactly those four gaps: mute the palette, add
fog/gouache texture, elongate the character. The dataset round-1
teacher prompts in `scripts/generate_teacher_dataset.py` already push
harder on all four and name the smoke failures in the negative prompt.

### Dataset round 1 verified (Version 5) + batch 2 / LoRA stage

Kaggle Version 5 committed dataset round 1: **20 clips, 448x832,
49 frames**, captions/manifest/contact sheet. Contact-sheet score
**6.5/10** — better than the 6/10 smoke, still not the target. Gaps:
bright saturated green/blue still present, limited fog/gouache,
character identity varies between clips, proportions still chibi.

Strict validation failed **only** because the validator was called
without its required `--dataset` argument. The precise command is:

```bash
python3 scripts/validate_dataset.py --dataset /kaggle/working/dataset_round1 --strict
```

The notebook now runs that validation itself (`RUN_VALIDATION`, and
automatically after a dataset batch) instead of only printing it.

Batch 2 support (merged style; round-1 clay clips = partial foundation after filtering, new batches emphasize detailed 2D animal storybook) in `scripts/generate_teacher_dataset.py`:
`--start-index 21 --seed-base 2000 --output-dir
/kaggle/working/dataset_round2` continues clip numbering and the
9-shot cycle, with even stronger prompts — almost-monochrome muted
fog-grey palette, no blue anywhere, thick fog, coarse matte gouache,
tall elongated adult proportions, the same fixed character description
verbatim in every prompt — and negatives naming bright / saturated /
blue / chibi / changing-identity failures.

LoRA stage: `scripts/train_lora.py` (diffusers + peft, dry-run
default, explicit `--run`). It precomputes VAE latents + text
embeddings, frees the VAE/text encoder, trains a rank-16 (32 optional)
LoRA on the frozen fp16 Wan transformer with gradient checkpointing,
batch 1 + gradient accumulation, flow-matching loss, heartbeat prints,
checkpoint/resume (keep last 3), adapter saved to
`/kaggle/working/lora_round1`. First Kaggle run is a smoke:
`--run --max-steps 5 --save-every 5`, prove checkpoint + `--resume
auto`, then the real run. Exact runtime risks (diffusers signature
drift, LoRA target names, FastWan→VACE adapter transfer) are listed in
the script docstring and fail loudly instead of training blind.

### Next steps

1. ~~Visual scoring of smoke frames~~ — done: **6/10** (see above).
   Palette/fog/gouache/proportions are the training targets.
2. ~~Dataset round 1~~ — done, Version 5, 20 clips, 6.5/10 (above).
   Validate precisely (`--dataset ... --strict`), LoRA smoke 5 steps,
   resume proof, LoRA round 1; batch 2 (`--start-index 21`) with
   stronger prompts for round 2.
3. **VACE conversion smoke** with one lawful own/licensed source clip
   (33–49 frames): proves the actual video-to-animation product path
   with depth/pose/reference control.

## Kaggle T4 x2 Constraints

- 2x T4, 16 GB VRAM each. Train on one GPU first; use the second for data prep/evaluation or data-parallel only if the trainer proves stable.
- ~30 GPU hours/week quota, 12-hour max session. A session that dies without a checkpoint wastes quota.
- ~29 GB RAM, 21.0 GB `/kaggle/working`. FastWan weights alone are 29.2GB, so weights go to ephemeral `/tmp/models` via `snapshot_download` and are re-downloaded per session; only outputs/checkpoint metadata persist. Keep only the best 2–3 checkpoints.
- T4 has no bf16 tensor-core advantage like newer cards; expect fp16/fp8 paths and slower steps. Low resolution and short clips first: 416x240 / 480p-class, 33–81 frames.
- Internet on Kaggle must be enabled for downloads, and downloads happen only when the run flag explicitly allows them.

## Success Criteria

Prototype passes if, on held-out real videos never used in training:

1. A 5-second vertical clip converts into the target animation style recognizably.
2. Same character identity, clothes, and background hold across the clip.
3. Motion follows the source video; no frozen or melting movement.
4. Flicker is low enough to watch without distraction.
5. Faces and hands do not break in normal, non-extreme motion.
6. Inference cost/time per 5 seconds is measured and low enough to sell as a service/API.
7. The pipeline runs end to end from upload-style input to finished MP4 with audio.

Stretch goal: 15-second chunk with scene-consistent style and a clean stitch.

## Risks

- **Dataset rights:** Training on scraped or copyrighted video creates legal and marketplace risk. I use only own, licensed, public-domain, synthetic, or rights-cleared teacher-generated pairs. See `DATASET_PLAN.md`.
- **Style copying:** The reference reel defines a style direction, not characters, scenes, or assets to copy.
- **Teacher cost:** Generating paired data with a paid API can eat the $100 budget. Generate small, filter hard, reuse everything.
- **T4 limits:** 720p training will be slow and memory-tight. Prototype at low resolution, upscale output.
- **Identity drift:** The most likely failure. Mitigated by keyframes, controls, director instructions, and QC retakes.
- **Quota burn:** Long uncheckpointed runs are banned in this project.

## GitHub → Kaggle Workflow

GitHub is connected to Kaggle. Code lives in GitHub; GPU work happens in Kaggle; weights, datasets, and checkpoints never go in git.

- Repo: `inkfinity-video-animation` under `malik1214aqeel-glitch` (created, pushed).
  In the notebook this is the `REPO_URL` variable — set it once after repo creation:
  `https://github.com/malik1214aqeel-glitch/inkfinity-video-animation.git`
- Push only the text files listed in `GITHUB_PUSH_MANIFEST.md`.
- In Kaggle: import/open `kaggle/inkfinity_video_animation.ipynb`, enable GPU T4 x2 + Internet, set `REPO_URL`, flip `ALLOW_CLONE = True` to clone/pull the repo into `/kaggle/working/inkfinity-video-animation`.
- Flip flags one stage at a time: clone → environment check → install → download weights → one smoke clip. No auto-training by default.
- Outputs and checkpoints save under `/kaggle/working/output` (the ~20GB saved space). Push code/config fixes back to GitHub after each session; never push weights, datasets, outputs, or secrets.

## Exact Next Run Steps

Done: GitHub repo created/pushed; FastWan Kaggle smoke verified
2026-12-28 (see above).

1. ~~Score the smoke frames~~ — done, 6/10; quota ~41–42 min/30h used.
2. ~~Dataset round 1~~ — Version 5 done (20 clips, 6.5/10). Validate
   precisely — `--dataset` is required (its omission was the Version 5
   validation failure):
   `python3 scripts/validate_dataset.py --dataset /kaggle/working/dataset_round1 --strict`
   Notebook: `RUN_VALIDATION=True` runs exactly this.
3. VACE conversion smoke on one own/licensed clip, 33–49 frames,
   weights to `/tmp/models`, CPU offload + VAE tiling/slicing.
4. Generate captions from the template:
   `python3 scripts/make_captions.py --dataset /path/to/dataset --style-file STYLE_TARGET.md`
5. Train style LoRA round 1: `scripts/train_lora.py --run
   --max-steps 5 --save-every 5` smoke first, prove checkpoint +
   `--resume auto`, then raise steps (adapter ->
   `/kaggle/working/lora_round1`). Batch 2 dataset:
   `--start-index 21 --seed-base 2000 --output-dir
   /kaggle/working/dataset_round2`.
6. Evaluate with `scripts/eval_report.py`, then decide round 2 from failures.

## Package Contents

- `SPECIALIZATION.md` — the one-job rule: single style, repeated training rounds, no modes
- `STYLE_TARGET.md` — locked style sheet and prompt
- `PRETRAINED_MODELS.md` — fast-route bases, licenses, use/avoid decisions
- `DATASET_PLAN.md` — lawful paired-dataset strategy
- `GITHUB_PUSH_MANIFEST.md` — exact text files to push to the GitHub repo
- `configs/` — diffusion-pipe dataset + Wan LoRA starting configs
- `scripts/` — pretrained smoke, teacher dataset generation (batch 1/2+), dataset validation, LoRA training, captions, evaluation
- `kaggle/` — GitHub→Kaggle notebook + training runner with safeguards
- `director/` — ~1B director model prompts and JSON schemas
- `TEST_REPORT.md` — local test results for this package

— Inkfinity

### Version 8 LoRA smoke failure fix (2026-12-28)

Version 8 failed after 3963s (quota 2:54/30h, no checkpoint): the dataset
cell reran during LoRA smoke, all clips were encoded before step 1, and
the traceback was truncated. Fixes: notebook master gate
`STAGE = "lora_smoke"` (smoke/dataset cells re-check STAGE and skip);
`scripts/train_lora.py --run --smoke` encodes only 4 clips at 33 frames,
GPU VAE/text encode, latent cache, checkpoint at step 5, full traceback
to `/kaggle/working/lora_error.txt`. Do not rerun dataset generation for
a LoRA smoke.

### Eval / VACE / final package (2026-12-28)

- `scripts/eval_lora.py`: FastWan + adapter on 6 held-out unseen
  prompts, clips + contact sheet + manifest (scores null until scored
  by eye), optional `--base-too` A/B.
- `scripts/vace_convert.py`: Wan2.1-VACE-1.3B-diffusers conversion, adapter
  loaded if compatible else exact error in `vace_report.json`
  (`--adapter-required` to fail instead of base fallback). Visuals
  only; original audio copied untouched via ffmpeg `-c:a copy`.
- `scripts/_runtime.py`: heartbeat, traceback files, low-memory load,
  adapter loading, and torchao guard — torchao is ALWAYS force-uninstalled
  (`pip uninstall -y torchao`) before diffusers/peft import in every
  entrypoint — even when it imports cleanly, because it still breaks
  peft — and never reinstalled; notebook install cell uninstalls
  after pip install for the same reason.
- Notebook stages: `combined` (default) `|lora_smoke|smoke|dataset|
  validate|lora|eval|vace|package|idle` (18 cells, STAGE-gated).
  Combined runs one commit in exact order: dataset merge (searches
  `/kaggle/input` + `/kaggle/working` regardless of attached input
  version, dedupe + strict validate) -> train/copy adapter -> eval
  -> round2 -> VACE -> package. VACE base is the official Diffusers
  repo `Wan-AI/Wan2.1-VACE-1.3B-diffusers` (`model_index.json`);
  the non-diffusers repo has none and is never a fallback.
