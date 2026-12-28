# Specialization — One Job Only

One job: convert source video visuals into the single merged painterly storybook style in `STYLE_TARGET.md` — matte gouache miniature feel + detailed 2D illustration, fine ink contours, detailed fur/wool, emotional animal/human close-ups, flock/crowd, fog muted palette.

- Both reference reels are the same style family; merged target, clay dataset not discarded.
- Trigger stays `inkfinity_anim` everywhere for dataset/LoRA consistency.
- Round-1 clay clips are a partial foundation after filtering; new batches emphasize detailed 2D animal storybook.
- No second style/mode: no anime, Pixar/3D, clean vector, general animation menu.
- Visual conversion only. Preserve source voice/music untouched; no voice/music work.
- Original subjects only; never copy reference characters/scenes/text/assets, never train on reels.
- Pretrained Wan2.1-VACE-1.3B / FastWan are base/teacher only; product is the specialized LoRA/control adapter.
- Train -> eval unseen -> filter/fix dataset -> train again, within 30 GPU hours. Heartbeat prints, committed Kaggle versions, checkpoint/resume, strict validation before training.
- ~1B director only plans/QCs this one conversion; off-style drift is QC failure.
