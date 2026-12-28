# Style Target — Merged Painterly Storybook Animation

## Decision (2026-12-28, Sir correction)

Both reference reels are the **same style family**. Merge them; do not discard the clay dataset.

- Reel A: @tudormorari.ai `DhVFDyPIQq2` — painterly stop-motion / clay-puppet miniature diorama, matte gouache, fog, muted palette, elongated character, huge dark eyes, mustard accent, cinematic scale contrast.
- Reel B: @nexus.techai `DhbEoQftIZL` — detailed 2D storybook illustration, soft watercolor/gouache, fine ink contours, detailed fur/wool, emotional animal close-ups, flock scenes, muted winter palette, cinematic poster composition.

**Merged target:** painterly storybook animation combining matte gouache miniature feel + detailed 2D illustration. Visual conversion only; preserve source voice/music untouched; no audio work. References are style references only — never download for training, never copy characters, scenes, story, text, or assets. Original subjects only.

Trigger stays **`inkfinity_anim`** in every caption so round-1 clay clips remain usable as a partial foundation after filtering. New dataset batches emphasize detailed 2D animal storybook shots.

## Visual lock

- Vertical 9:16, cinematic storybook poster composition, hard cuts, scale contrast: aerial tiny figure, extreme face/paw close-ups, low-angle crowd/flock.
- Soft watercolor/gouache washes, matte pigment grain, visible dry brushstrokes, miniature-diorama depth, shallow depth of field, blurred foreground.
- Fine delicate ink contours defining fur, wool, hair, feathers, stone, cloth — not thick cartoon outlines, not clean vector.
- Detailed fur/wool strands, expressive animal faces, emotional eyes, scars/weathering where original subject calls for it, consistent character identity, face, markings, clothes, object scale in every frame.
- Muted winter/fog palette: fog grey-white, charcoal, pale cream, dull olive/moss, slate blue-grey, one warm mustard/amber accent. Diffuse overcast light, atmospheric fog, soft shadows, melancholic folk-tale mood.
- Subjects: guardian animals, flock/herd, lamb/small animal, human-animal bond, villagers/crowd, hills, stone walls, castle/manor in fog, night guard scenes.
- Motion: smooth filmic movement with slight painterly texture boil; no morphing anatomy, melted faces, changing markings, flicker.

## Style prompt

```text
inkfinity_anim style, vertical 9:16 painterly storybook animation, detailed 2D illustration with matte gouache miniature-diorama feel, soft watercolor washes, pigment grain, visible dry brushstrokes, fine delicate ink contours, detailed fur and wool strands, emotional animal and human close-ups, flock and crowd scenes, muted winter fog palette of fog grey charcoal pale cream dull olive slate blue-grey, one warm mustard amber accent, diffuse overcast light, atmospheric fog, soft shadows, shallow depth of field, cinematic poster composition, scale contrast, consistent character identity markings and object scale, smooth filmic motion with slight painterly texture boil
```

## Negative prompt

```text
anime, Pixar, glossy 3D render, photorealistic, live action, clean vector illustration, thick cartoon outlines, bright saturated colors, blue sky, sunny cheerful palette, polished plastic clay, glossy CGI, chibi, changing face, changing markings, changing clothes, extra limbs, extra fingers, distorted animal anatomy, melted flock faces, morphing, flicker, text, subtitles, watermark, logo
```

## Caption template

```text
inkfinity_anim style animation of {original_subject}, {action}, {setting}, {camera}, detailed 2D painterly storybook illustration, matte gouache miniature feel, fine ink contours, detailed fur/wool, muted winter fog palette, warm mustard accent, diffuse overcast light, atmospheric fog, consistent character identity
```

## Dataset shots (new batches)

Guardian animal closeup, flock, lamb/small animal, human/animal bond, landscape, night guard, fear/trust faces, crowd, aerial, hands/paws.

## Round-1 clay clips

Version 5, 20 clips, 6.5/10: **partial foundation, filtered**. Keep fog/castle/closeup clips with consistent identity; reject/down-weight bright saturated, chibi, identity-varying clips. They teach palette/fog/miniature feel; new batches teach detailed 2D fur/wool, fine contours, animal emotion. Strict validation still required: `python3 scripts/validate_dataset.py --dataset /kaggle/working/dataset_round1 --strict`.

## Acceptance

Viewer recognizes one painterly storybook family across human and animal shots; same face/markings/clothes/scale; detailed fur/wool readable; fog muted palette; no melted flock/crowd faces; original characters/story only.
