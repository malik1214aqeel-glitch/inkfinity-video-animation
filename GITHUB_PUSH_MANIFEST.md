# GitHub Push Manifest — inkfinity-video-animation

Repo to create: `inkfinity-video-animation` under `malik1214aqeel-glitch`.
Kaggle clones/imports this repo; set its URL as `REPO_URL` in
`kaggle/inkfinity_video_animation.ipynb` after creation.

## Push These Text Files (exact list)

```text
README.md
SPECIALIZATION.md
STYLE_TARGET.md
PRETRAINED_MODELS.md
DATASET_PLAN.md
GITHUB_PUSH_MANIFEST.md
TEST_REPORT.md
MODEL_CARD.md
INFERENCE.md
.gitignore
configs/dataset.toml
configs/wan_lora_config.toml
director/director_prompt.md
director/director_schema.json
director/example_output.json
kaggle/inkfinity_video_animation.ipynb
kaggle/kaggle_train.py
scripts/pretrained_smoke.py
scripts/generate_teacher_dataset.py
scripts/train_lora.py
scripts/validate_dataset.py
scripts/make_captions.py
scripts/eval_report.py
scripts/_runtime.py
scripts/eval_lora.py
scripts/vace_convert.py
tests/fixture/captions.csv
tests/fixture/train/clip_0001.txt
tests/fixture/train/clip_0002.txt
tests/fixture/train/clip_0003_duplicate.txt
```

## Do NOT Push

- `tests/fixture/train/*.mp4` — binary test fixtures; regenerate locally with
  ffmpeg if needed. No binary media in git.
- `tests/fixture/manifest.json` — generated output, duplicates dataset state.
- `tests/EVAL_*.md` — generated evaluation output.
- Model weights, LoRA checkpoints, datasets, generated clips, outputs.
- Secrets, tokens, Kaggle/GitHub credentials of any kind.

The included `.gitignore` enforces these exclusions.

## After Pushing

1. In Kaggle, open/import `kaggle/inkfinity_video_animation.ipynb`.
2. Enable GPU T4 x2 + Internet.
3. Set `REPO_URL = "https://github.com/malik1214aqeel-glitch/inkfinity-video-animation.git"`.
4. Notebook `STAGE="combined"` default: dataset merge -> train/copy adapter -> eval -> round2 -> VACE (`Wan-AI/Wan2.1-VACE-1.3B-diffusers`) -> package, searching `/kaggle/input` + `/kaggle/working` regardless of input version. Single stages also available; STAGE gates cells (Version 8 reran dataset during LoRA smoke). torchao always force-uninstalled before peft, never reinstalled.
5. Commit versions (Save & Run All) so output files persist; keep heartbeat prints in long cells — silent cells >4s fail Kaggle commit with `CellTimeoutError` (proven 2026-12-28).

Combined/torchao/VACE-diffusers fix 2026-12-29; push list still 30 files. Merged style 2026-12-28: trigger `inkfinity_anim` unchanged; round-1 clay clips filtered foundation; new batches detailed 2D animal storybook. Push list 30 files (added MODEL_CARD/INFERENCE/_runtime/eval_lora/vace_convert).
