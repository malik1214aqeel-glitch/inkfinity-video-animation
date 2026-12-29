# Test Report — Local Package Verification

Date: 2026-12-28
Environment: local VM, Python 3.12.3, ffmpeg/ffprobe available, no GPU.
No money spent, no accounts used, no model weights downloaded, no
Instagram content downloaded.

## Fixture

Tiny synthetic dataset under `tests/fixture/train/` generated locally with
ffmpeg lavfi (no copyrighted media):

- `clip_0001.mp4` — 2s test pattern, 240x426, 16fps, with valid caption
- `clip_0002.mp4` — 2s color bars, no caption initially, CSV row provided
- `clip_0003_duplicate.mp4` — exact copy of clip_0001, to test duplicate detection
- `tests/fixture/captions.csv` — subject/action/setting/camera for clip_0002

## Results

### scripts/validate_dataset.py — PASS
- Before captions: found 3 videos, 6.0s total duration via ffprobe,
  2 missing captions, 1 exact duplicate (`clip_0003_duplicate.mp4` ==
  `clip_0001.mp4`), manifest JSON written.
- After captions: 0 missing captions, duplicate still detected.
- `--strict` correctly exits 1 while the duplicate exists.

### scripts/make_captions.py — PASS
- `--dry-run` printed planned writes without writing.
- Real run wrote 2 captions, skipped 1 existing, used CSV fields for
  clip_0002, fell back to generic template for the duplicate and warned
  that generic captions need refinement before training.
- All generated captions start with trigger word `inkfinity_anim`.

### scripts/eval_report.py — PASS
- Generated `tests/EVAL_lora_smoke_v0.md` listing 3 fixture clips with
  the 7-criterion scoring rubric. No scores invented.

### kaggle/kaggle_train.py safe mode — PASS
- Ran locally with default flags: environment check printed, GPU absence
  warned, quota rules printed.
- `ALLOW_DOWNLOADS=False` skipped clone/install/download.
- `RUN_TRAINING=False` skipped training. Nothing downloaded or trained.

### Configs and schemas — PASS
- `configs/dataset.toml` and `configs/wan_lora_config.toml` parse as TOML.
- `director/director_schema.json`, `director/example_output.json`, and
  fixture `manifest.json` parse as JSON.
- Director example style instruction starts with `inkfinity_anim`.
- All Python files compile (`py_compile`) and scripts are executable.

## Not Tested (requires Kaggle GPU session)

- diffusion-pipe installation and Wan2.1 1.3B weight download.
- Actual LoRA training steps, VRAM fit on T4 16GB, seconds/step.
- Checkpoint save/resume inside a real Kaggle session.
- Director model inference and JSON reliability.
- Any style quality: STYLE_TARGET.md fields await browser frame inspection.

## Blockers

1. `STYLE_TARGET.md` visual fields are pending the separate browser
   inspection of the second reel. No visual details were assumed.
2. No paired dataset exists yet; DATASET_PLAN.md defines how to build one
   lawfully. Training must not start on unvalidated or unlicensed data.
3. Kaggle paths in configs are placeholders to adjust in the notebook.

## Update 2026-12-28 — Fast Pretrained Route + GitHub→Kaggle

Sir's instruction: use already-trained models for fast work; GitHub connected
to Kaggle. Package updated; still no weights downloaded, no GPU used locally.

### Added
- `PRETRAINED_MODELS.md` — candidate table with exact Hugging Face IDs,
  licenses, use/avoid decisions: Wan2.1-VACE-1.3B-diffusers conversion base +
  FastWan2.1 teacher/preview + small style LoRA + 1B director. CC BY-NC anime
  LoRA avoided; LTX claymation LoRA marked verify-before-use; Softbox-1.3B
  benchmark-only.
- `kaggle/inkfinity_video_animation.ipynb` — 8 cells: REPO_URL config,
  clone/pull, GPU/RAM/disk/quota check, pinned-ish install behind flag,
  weight download behind flag, one 49-frame vertical smoke, save/stop rules.
  No secrets, no auto-training by default.
- `scripts/pretrained_smoke.py` — dry-run default, explicit `--run`,
  `--model {fastwan,vace}`, STYLE_TARGET default prompt, T4-sized
  448x832 / 33–81 frames, clear errors when torch/diffusers/CUDA missing.
- `GITHUB_PUSH_MANIFEST.md` + `.gitignore` — exact text files to push to repo
  `inkfinity-video-animation`; binary fixtures, generated manifests/evals,
  weights, datasets, outputs, and secrets excluded.
- README updated: fast-route architecture, 30h allocation (1 smoke / 4 teacher
  dataset / 8 LoRA R1 / 3 eval / 8 LoRA R2+control / 3 final / 3 reserve),
  GitHub→Kaggle workflow with REPO_URL placeholder.

### New test results — PASS
- `pretrained_smoke.py --help` works; dry-run (fastwan, 49f) and dry-run
  (vace, 33f) print correct plans, download nothing, warn vace needs input.
- `pretrained_smoke.py --run` locally exits with clear PyTorch-missing error;
  no download attempted.
- Notebook JSON valid (nbformat 4, 8 cells); all code cells compile.
- TOML configs and director JSON still parse; all Python compiles.
- STYLE_TARGET.md is now filled from browser frame inspection (blocker 1
  from the earlier report is resolved).

### Still requires Kaggle
- FastWan/VACE weight download, VRAM fit, real smoke generation/conversion,
  seconds-per-clip measurement, LoRA training, checkpoint/resume.

## Update 2026-12-28 — Verified Kaggle FastWan Smoke

Notebook https://www.kaggle.com/code/malik0963/inkfinity-video-animation
GPU T4 x2, 15360 MiB each; quota initially 30h; session ~32 min, stopped;
login preserved. Clone/install OK. Quick Save version
"Inkfinity AniConvert smoke".

- Result: 206.8s generation, `/kaggle/working/output/pretrained_smoke.mp4`,
  150264 bytes, 448x832, 49 frames, 16fps, 3.0625s.
- Fix 1: `huggingface-cli` deprecated → `huggingface_hub.snapshot_download`
  (smoke script, notebook download cell, `kaggle_train.py`).
- Fix 2: FastWan 29.2GB exceeds 21.0GB `/kaggle/working` → weights to
  ephemeral `/tmp/models` (`--download-dir`, notebook `MODELS_DIR`,
  trainer `MODEL_DIR`); outputs/checkpoint metadata in `/kaggle/working`.
- Fix 3: `pipe.to("cuda")` CUDA-OOM → `enable_model_cpu_offload()` + VAE
  tiling/slicing in `scripts/pretrained_smoke.py` (both FastWan and VACE).
- One-style specialization rule unchanged. Pipeline proof only; style
  quality not yet scored.

### Next steps
1. Visual scoring of smoke frames vs `STYLE_TARGET.md`.
2. VACE conversion smoke with lawful own/licensed source clip.
3. Dataset round 1, validation `--strict`, then LoRA round 1.

### Local re-check after patch — PASS
- `pretrained_smoke.py --help` shows `--download-dir` (default `/tmp/models`).
- Dry-run fastwan 49f and vace 33f print snapshot_download -> /tmp/models
  and CPU-offload/VAE-tiling plan; nothing downloaded.
- All Python compiles; notebook JSON valid (8 cells, code cells compile);
  TOML configs parse; push manifest 23 files, none missing.

## Update 2026-12-28 — Committed Smoke Rerun, Score 6/10, Dataset Script

Quick Save had not committed the mp4 (fresh session: empty
`/kaggle/working`, Output 0 files), so the smoke was rerun committed:

- Version 3 commit failed: `CellTimeoutError`, Kaggle IOPub silent
  >4s during silent download. Fix: heartbeat print+flush every 2s in
  install/download/smoke cells.
- Version 4 "Inkfinity AniConvert smoke committed" succeeded in
  377.2s. Output: 55 files incl. `frame_start/middle/end.jpg` +
  `pretrained_smoke.mp4`, 448x832, 49 frames, 3.0625s.
- Quota: 00:32/30h before rerun; two commits added ~9.5 min; total
  roughly 41–42 min of 30h used. Login preserved, no logout.
- Visual score **6/10**: clay-puppet miniature diorama, sculpted
  tree/stone wall/grass/path, huge dark glossy eyes, mustard/orange
  scarf, olive robe, no hard outlines, consistent identity/scale,
  slight movement, no obvious morph/flicker in 3 frames. Gaps: bright
  saturated green + clear blue sky vs muted moss/fog-grey, no
  overcast fog, smooth polished 3D clay vs matte gouache, chibi round
  head vs elongated proportions. Training must mute palette, add
  fog/gouache, elongate.

### Added

- `scripts/generate_teacher_dataset.py` — dry-run default, explicit
  `--run`; default 20 FastWan clips, 448x832, 49 frames, into
  `/kaggle/working/dataset_round1/clips`; cycles the 9 locked shot
  types from `STYLE_TARGET.md` with original subjects/variations;
  every prompt = locked style core strengthened on muted palette,
  fog-grey overcast sky, rough matte gouache, elongated proportions;
  negative prompt names the smoke failures (saturated green, blue
  sky, polished clay, chibi). Heartbeat every 2s, resume/skip
  existing clips, writes `captions.csv` + per-clip `.txt` captions
  with `inkfinity_anim` trigger and `manifest.json`
  (prompt/seed/file/rights=teacher-generated-original). Weights to
  `/tmp/models` via `snapshot_download`; CPU offload + VAE
  tiling/slicing.
- Notebook dataset section behind `RUN_DATASET=False`,
  `DATASET_COUNT=20`, heartbeat subprocess streaming.

### Local checks

See final verification run in this update's commit message/report:
dry-run/help/compile/notebook JSON. No GPU, no downloads locally.

## Update 2026-12-28 — Dataset Round 1 Verified, Batch 2 + LoRA Stage

Kaggle Version 5: dataset round 1 committed, 20 clips 448x832 49f,
captions/manifest/contact sheet, contact-sheet score **6.5/10**. Gaps:
bright saturated green/blue, limited fog/gouache, identity varies,
chibi proportions. Strict validation failed only from omitting the
required `--dataset` argument; precise command:
`python3 scripts/validate_dataset.py --dataset /kaggle/working/dataset_round1 --strict`.

### Changes
- Notebook (13 cells): `RUN_VALIDATION` cell runs the exact validator
  command with heartbeat; dataset cell auto-validates after generation;
  config adds `DATASET_START_INDEX`/`DATASET_SEED_BASE` (batch 2:
  21/2000, `/kaggle/working/dataset_round2`) and LoRA flags
  (`RUN_LORA`, rank 16, smoke `LORA_MAX_STEPS=5`, resume).
- `scripts/generate_teacher_dataset.py`: `--start-index` continues
  numbering/shot cycle; stronger batch-2 prompts (almost-monochrome
  muted fog-grey, no blue anywhere, thick fog, coarse matte gouache,
  elongated adult proportions, fixed character description verbatim);
  negatives add bright/saturated/blue/chibi/changing-identity;
  validation hints print the exact `--dataset ... --strict` command;
  manifest records dataset name/start_index/seed_base.
- `scripts/train_lora.py` (new): diffusers+peft LoRA training, dry-run
  default (stdlib only), explicit `--run`; caption trigger gate;
  precompute VAE latents + text embeddings then free VAE/text encoder;
  frozen fp16 transformer + rank 16/32 LoRA, gradient checkpointing,
  batch 1 + grad-accum, flow-matching logit-normal loss, heartbeat,
  checkpoint/resume keep-last-3, adapter to
  `/kaggle/working/lora_round1`. Runtime introspection fails loudly on
  diffusers signature/target-name drift.

### Local checks (this update)
- Batch-2 dry-run: clips 21-40, seeds 2000-2019, shot cycle continues
  (clip_0021 = hands_round_object), stronger prompt/negative shown,
  nothing written.
- `train_lora.py --help` OK; dry-run on `tests/fixture` lists 3
  captioned clips, exact validation command, rank/steps plan; no
  torch imported, nothing downloaded.
- Validator exact form `--dataset tests/fixture --strict` runs and
  exits 1 only for the known duplicate fixture.
- Notebook JSON valid, code cells compile; all Python compiles;
  push manifest 25 files, none missing. No accounts/GPU/push.

### Exact blockers before real LoRA training (Kaggle smoke must prove)
1. diffusers Wan `encode_prompt`/VAE/transformer-forward signatures in
   the installed Kaggle build (script introspects + fails exact).
2. LoRA target module suffixes exist in that build (script lists real
   names and aborts if none match).
3. Adapter trained on FastWan transformer loads into Wan2.1-VACE-1.3B
   for conversion; if not, retrain via `--model-dir/--model-repo`
   against VACE weights.
4. T4 VRAM fit + seconds/step at 448x832/49f (fallback `--frames 33`).


## Update 2026-12-28 — Merged Painterly Storybook Style

Sir correction: both reels same style family. Target merged: matte gouache miniature feel + detailed 2D illustration, fine contours, detailed fur/wool, emotional animal/human close-ups, flock/crowd, fog muted palette. Trigger stays `inkfinity_anim`; round-1 clay clips partial foundation after filtering; new dataset shots: guardian animal closeup, flock, lamb/small animal, human/animal bond, landscape, night guard, fear/trust faces, crowd, aerial, hands/paws. Visual only, preserve source voice/music. Local checks below in final verification.

### Local checks (merged style) — PASS
- Batch dry-run clips 21-40, seeds 2000-2019, 10 shot types cycled, nothing written.
- Invariants: 20 unique files; every prompt has `inkfinity_anim`, detailed 2D, fine ink contours, detailed fur, fog; negatives name bright/saturated/chibi/melted flock.
- `pretrained_smoke.py` dry-run shows merged prompt; `train_lora.py` dry-run fixture PASS.
- Validator `--dataset tests/fixture --strict` exits 1 only for known duplicate fixture.
- Notebook 13 cells compile; TOML/JSON parse; all Python compiles; `__pycache__` cleaned.

## Update 2026-12-28 — Version 8 LoRA Smoke Failure Fix

- Kaggle Version 8 LoRA smoke failed after 3963s; quota 2:54/30h used,
  no checkpoint. Causes: dataset generation cell reran (config gate did
  not apply), `train_lora.py` encoded all clips at 49f then 33f before
  step 1 (text encoder left on CPU, VAE tiling on), traceback truncated.
- Notebook fix: single master `STAGE = "lora_smoke"` gate. RUN_* flags
  derive from STAGE and smoke/dataset/validate/LoRA cells re-check STAGE
  themselves, so flipping a RUN_* flag alone cannot run the wrong stage.
  Skipped cells print SKIPPED and generate nothing. LoRA cell passes
  `--frames 33 --max-clips 4 --grad-accum 1` in lora_smoke and prints
  the tail of `/kaggle/working/lora_error.txt` on failure.
- `train_lora.py` fix: `--smoke` preset (max-clips 4, 33 frames,
  max-steps 5, save-every 5, grad-accum 1; explicit flags override),
  `--max-clips` subset applied BEFORE encoding, frames default 33,
  save-every clamped to max-steps so step 5 always checkpoints, GPU
  VAE + text-encoder encode (tiling off unless forced/OOM retry),
  latent+embed cache in `<output-dir>/latent_cache` (hit skips encode;
  all-cached loads transformer only), full traceback written to
  `/kaggle/working/lora_error.txt` + `<output-dir>/lora_error.txt`
  with 80-line tail printed, heartbeat retained.
- Local tests: notebook 13 cells compile; STAGE gate simulation gives
  RUN_SMOKE=False, RUN_DATASET=False, RUN_LORA=True, steps=5;
  `train_lora.py --help` OK; `--dataset tests/fixture --smoke` dry-run
  selects subset, 33f, grad-accum 1, checkpoint every 5; missing-dataset
  run exits 1 and writes full traceback file. Push list unchanged
  (25 files). No accounts/GPU/push.
- Next Kaggle run: pull, STAGE="lora_smoke", commit once. Expect encode
  4 clips only, checkpoint-000005, or lora_error.txt with exact cause.

## Update 2026-12-28 — Eval / VACE / Package Stage

- Added `scripts/_runtime.py` (heartbeat, torchao guard/uninstall,
  traceback, adapter load with exact incompatibility, contact sheet),
  `scripts/eval_lora.py` (6 unseen prompts, FastWan+adapter, contact
  sheet/manifest, `--base-too`), `scripts/vace_convert.py`
  (Wan2.1-VACE-1.3B, adapter-or-exact-report, visuals only, original
  audio `-c:a copy`), `MODEL_CARD.md`, `INFERENCE.md`.
- torchao guard wired into pretrained_smoke/generate_teacher_dataset/
  train_lora entrypoints + notebook install cell.
- Notebook 16 cells; STAGE gates eval/vace/package added; download cell
  fetches VACE weights in vace stage. Push list 30 files.
- Local tests PASS: compileall scripts+kaggle; --help OK for
  eval_lora/vace_convert/train_lora/pretrained_smoke/
  generate_teacher_dataset; eval dry-run 6 unseen prompts; vace
  dry-run; torchao guard probe (not installed locally); ffmpeg audio
  mux fixture proof (output streams video+audio, -c:a copy); notebook
  16 cells compile; STAGE sim eval/vace/package gates exclusive
  (dataset/LoRA off); manifest/paths 30 files all exist. No
  accounts/GPU/push.

## Update 2026-12-29 — Combined Stage / torchao / VACE-Diffusers Fix

- `_runtime.torchao_guard`: ALWAYS force `pip uninstall -y torchao`
  before diffusers/peft import, even when torchao imports cleanly
  (clean import still breaks peft attach_lora); no probe exemption,
  never reinstalled. Notebook install cell uninstalls after pip
  install. Mock test PASS: exactly one uninstall call, no probe.
- Notebook `STAGE="combined"` default (18 cells), one commit exact
  order: dataset merge -> train/copy adapter -> eval -> round2 ->
  VACE -> package. Merge/adapter search `/kaggle/input` +
  `/kaggle/working` regardless of attached input version; merge
  dedupes by SHA-256, rebuilds captions.csv/manifest, strict
  validates; adapter copied from any version or round1 trained
  before eval; round2 resumes round1 checkpoint when present;
  VACE source falls back to attached source/preview/merged clip;
  package prefers round2 adapter.
- VACE base: official `Wan-AI/Wan2.1-VACE-1.3B-diffusers`
  (`model_index.json`) in vace_convert/pretrained_smoke/notebook/docs.
  Non-diffusers `Wan-AI/Wan2.1-VACE-1.3B` has no model_index.json;
  scripts raise exact error if missing, never fall back to it.
- Local tests PASS: compileall scripts+kaggle; --help OK
  eval/vace/train/smoke/dataset; eval+vace+train-smoke dry-runs
  (vace dry-run shows diffusers repo); notebook 18 cells compile,
  combined markers in order cells 12-16, config sim combined flags;
  merge simulation across two fake input versions deduped 3->2
  clips, strict validation passed, adapter copied from input.
  Push list still 30 files. No accounts/GPU/push.
