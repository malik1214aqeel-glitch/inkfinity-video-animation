# Style Target — Second Reel Only

## Known Metadata (verified)

- Creator: **@tudormorari.ai** (Morari Tudor | AI Animations & Creative Workflows)
- Reel: https://www.instagram.com/reel/DhVFDyPIQq2/
- Caption: **“animation inside Kling 4.5”**
- Posted: 2026-12-24
- Engagement at check time: ~1.68M likes, ~1,648 comments
- Creator bio: “Learn AI animation from scratch” / AI Animation Lab
- Sir's instruction: focus on this second style only. Ignore the first reel's style.
- Sir's specialization rule: the final model is specialized only on this animation style for video-to-animation — one job, trained multiple times. No multi-style support, no anime/Pixar/3D/general animation modes. See `SPECIALIZATION.md`.
- Browser frame inspection completed 2026-12-28. Read-only; nothing liked, saved, followed, or messaged.

## Rules

- This reel is a **style reference only**.
- Do **not** download the reel for training.
- Do **not** copy its characters, faces, scenes, story, text, or assets.
- Train on own/licensed/synthetic/teacher-generated pairs that share the *rendering style*, not the creator's content.
- Our model should be cleaner than the reference: lock character identity and object scale; do not learn anatomy morphing or crowd-face melting as desired behavior.
- This sheet is the model's only output style. Any frame that drifts toward another style family (anime, glossy 3D, flat vector, saturated cartoon) is a defect, in training data and in output alike.

## Verified Visual Style

### Rendering type
- **2.5D painterly stop-motion / clay-puppet miniature-diorama look**, generated as AI video.
- Not anime, not clean Pixar-style 3D, not flat vector 2D.
- Forms are softly sculpted and rounded like maquettes.
- Surfaces are matte gouache/oil-paint texture rather than glossy CGI.
- Almost no hard ink outline. Edges are soft, slightly wobbly/boiling, defined by value and color changes.
- Hair, stone, grass, cloth, and skin carry visible brushy/painterly texture.

### Characters (style traits only; create original characters)
- Elongated, lanky proportions; thin limbs; oversized/long head.
- Long pale face and nose; huge dark glossy eyes with droopy lids; tiny mouth.
- Spiky black sculpted hair clumps.
- Faint red scratch/blush marks on cheeks.
- Muted olive/brown clothing; one strong warm accent garment.
- Supporting figures: gaunt, elongated faces, heavy brows, muted brown/grey/olive robes.
- Reference weakness to avoid: proportions, face shape, hand size, and crowd anatomy morph between shots.

### Color and light
- Muted, desaturated, melancholic palette.
- Moss/olive green hills, foggy grey-white sky, charcoal/black hair, pale cream skin, olive-brown clothing.
- Mustard-ochre accent and slate/blue-grey object accent.
- Castle/crowd material shifts colder and greyer; hills stay green but overcast.
- Diffuse overcast daylight, soft shadows, atmospheric fog/haze, gentle vignetting.
- Shallow depth of field with blurred foreground objects.
- Most materials matte; small glossy highlight only on smooth objects.

### Backgrounds
- Simplified miniature landscapes: rolling green hills, round stylized trees, fog, dry-stone walls, grey gothic castle/manor with steep roofs and small windows.
- Painterly, low-frequency detail; storybook diorama rather than realistic environment.
- Backgrounds support scale contrast and mood; they do not compete with the character.

### Motion and camera
- Vertical 9:16.
- Cinematic scale contrast: extreme aerial/top-down tiny figure, extreme face/hand/object close-ups, low-angle crowd, tracking/rolling shots with strong motion blur.
- Fast montage cuts, roughly 1–3 seconds per sampled shot.
- Hard cuts; no visible dissolve/wipe in sampled frames.
- Smooth filmic motion feel, approximately 24fps feel, with mild stop-motion texture boil.
- Exact fps, duration, ending, and audio could not be verified from logged-out playback.

### Text and audio
- No subtitles, dialogue captions, title cards, watermark, or other on-screen text visible in sampled frames.
- Audio/dialogue not verified.

### Source type evidence
- Looks like **generated animation from images/prompts**, not converted real video.
- Evidence: caption says “animation inside Kling 4.5”; creator branding is AI animation; proportions and object scale change between shots; crowd faces/hands distort; painterly textures boil/morph; environments are miniature-diorama simplified.

### Sampled shot types to train separately
1. Aerial landscape with tiny original figure.
2. Face close-up with large eyes and wind-blown accent garment.
3. Hands holding a smooth round object, hills behind.
4. Tracking shot beside a rolling object with motion blur.
5. Top-down dry-stone wall across green grass.
6. Fearful face close-up against stone texture.
7. Grey gothic castle/manor in fog.
8. Foggy hill crowd in muted robes.
9. Low-angle crowd with raised arms against grey sky.

Exact plot causality and full scene order were not verified; do not recreate the reference story.

## Style Prompt

Keep trigger word `inkfinity_anim` in every training caption so the LoRA binds the style to one token. Every caption uses the same style descriptors below; only subject, action, setting, and camera words change. A caption describing any other style is invalid and the clip is rejected.

```text
inkfinity_anim style, vertical 9:16 painterly stop-motion storybook animation,
2.5D clay-puppet miniature diorama, matte gouache texture, soft sculpted forms,
no hard outlines, wobbly hand-painted edges, muted desaturated palette of moss
green, olive, fog grey, charcoal and pale cream, one mustard-ochre accent,
diffuse overcast lighting, atmospheric fog, soft shadows, shallow depth of
field, blurred foreground, melancholic European folk-tale mood, original lanky
character with elongated proportions, long pale face, huge dark glossy eyes
with droopy eyelids, tiny mouth, spiky black sculpted hair, simplified rolling
green hills, round stylized trees, dry-stone walls, grey gothic castle in fog,
cinematic scale contrast, extreme aerial tiny figure, extreme close-up face
and hands, low-angle crowd, tracking shot with motion blur, fast hard-cut
montage, smooth filmic motion with slight stop-motion texture boil, consistent
character identity and object scale
```

Negative prompt:

```text
anime, Pixar, glossy 3D render, photorealistic, live action, clean vector
illustration, hard ink outlines, saturated colors, sunny blue sky, modern
clothing, text, subtitles, watermark, logo, extra fingers, distorted faces,
changing character design, changing object size, flicker, morphing anatomy
```

## Training Caption Template

```text
inkfinity_anim style animation of {original_subject_description}, {action},
{setting}, {camera_movement}, painterly stop-motion miniature diorama,
matte gouache texture, no hard outlines, muted moss green olive and fog grey
palette, mustard-ochre accent, diffuse overcast light, atmospheric fog,
soft shadows, shallow depth of field, consistent character identity
```

## Acceptance Check

A generated clip matches the target style only if a viewer who knows the reference style recognizes the same rendering family, while the character, scene, and story are clearly original. It must also beat the reference on consistency: same face, same clothes, same object size, no melted crowd faces, no broken hands.

This acceptance check is the whole product test: one input video, this one style out. There is no second style to fall back on, so repeated training rounds (train → eval on unseen clips → fix dataset → train again) continue until this check passes reliably.

## Baseline Score — Committed FastWan Smoke, 2026-12-28

Version 4 "Inkfinity AniConvert smoke committed" (377.2s, Output 55
files incl. start/middle/end frames + mp4, 448x832 49f 3.0625s; quota
roughly 41–42 min/30h used after the heartbeat fix for the Version 3
commit `CellTimeoutError`) scored **6/10** against this sheet:

- Pass: clay-puppet miniature diorama, sculpted tree/stone wall/
  grass/path, huge dark glossy eyes, mustard/orange scarf, olive robe,
  no hard outlines, consistent identity/scale, slight movement, no
  obvious morph/flicker in 3 frames.
- Fail: bright saturated green + clear blue sky (target: muted
  moss/fog-grey), no overcast fog, smooth polished 3D clay (target:
  matte gouache), chibi round head (target: elongated proportions).

Correction descriptors now mandatory in teacher/training prompts:
heavily muted desaturated palette, grey-white overcast sky, thick
atmospheric fog, rough matte gouache with dry brushstrokes/pigment
grain, tall lanky elongated proportions with long thin limbs. Negative
prompt must name: bright saturated colors, vivid green grass, clear
blue sky, sunny daylight, smooth polished 3D clay, glossy plastic,
chibi, round head, short stubby body. Implemented in
`scripts/generate_teacher_dataset.py`.
