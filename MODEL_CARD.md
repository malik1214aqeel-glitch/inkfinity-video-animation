# Inkfinity AniConvert — Model Card

I built Inkfinity AniConvert to do one job well: convert a source video
into a single painterly storybook animation style — detailed 2D
illustration, matte gouache miniature feel, fine ink contours, detailed
fur/wool, muted fog palette, emotional animal/human close-ups. It is
visuals only; the source video's voice and music are preserved untouched.

## Architecture

- Conversion base: `Wan-AI/Wan2.1-VACE-1.3B-diffusers` (Apache-2.0), video-to-video
  editing with structure/motion preserved from the source.
- Style adapter: rank-16 LoRA (trigger `inkfinity_anim`) trained in
  repeated rounds on lawful teacher-generated/original clips in the one
  target style. No multi-style modes.
- Teacher/preview: `FastVideo/FastWan2.1-T2V-1.3B-Diffusers` (Apache-2.0).
- Director: small ~1B VLM plans shots/settings and QCs output for this
  one conversion style (`director/`).

## Training data

Original teacher-generated clips only (rights recorded per clip in the
dataset manifest), filtered against `STYLE_TARGET.md`. Reference reels
were style direction only — no characters, scenes, text, or assets copied.
Dataset round 1: 20 clips, contact-sheet score 6.5/10. Merged storybook
round 2: 20 clips, 7/10. Scores are visual checks, not guarantees.

## Intended use / limits

- Vertical 9:16 short chunks (448x832, 33–49 frames proven on Kaggle T4);
  stitch chunks and restore original audio for longer videos.
- Identity/motion consistency is the main failure mode; QC every chunk,
  retake failures. Faces/hands in extreme motion may break.
- Adapter transfer FastWan→VACE must be verified per checkpoint
  (`vace_report.json` records `adapter_loaded` or the exact error); if
  incompatible, retrain against VACE weights.
- Not for impersonation, deceptive media, or converting footage you do
  not own/license. Disclose AI generation where a platform requires it.

## Evaluation

`scripts/eval_lora.py` generates held-out unseen-prompt clips + contact
sheet; scores are recorded by eye against `STYLE_TARGET.md` (null =
unscored). `scripts/vace_convert.py` proves the real conversion path on
an own/licensed source clip with original audio copied untouched.

— Inkfinity (Aqeel Hussain), Senior Software Engineer
