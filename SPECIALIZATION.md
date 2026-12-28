# Specialization Rule — One Job Only

Sir's instruction (2026-12-28):

> "Make it specialized only on this animation style video to animation so it will become easy for the model cause it will have only one job which it got trained multiple times"

This is a hard product rule for Inkfinity AniConvert, not a preference.

## The One Job

```text
Input:  real video
Output: the same video converted into ONE animation style —
        vertical 2.5D painterly stop-motion / clay-puppet miniature
        diorama, matte gouache texture, no hard outlines, muted
        moss/olive/fog-grey palette, mustard-ochre accent, overcast
        fog, elongated characters with huge dark eyes, cinematic
        aerial/close-up scale contrast, hard cuts.
        (Full lock: STYLE_TARGET.md)
```

That is the entire product. The model does not need to be smart about
anything else, so every GPU hour, every dataset clip, and every caption
teaches the same single conversion. A narrow job trained repeatedly is
easier for a 1.3B model than a general job trained once — that is the
whole strategy.

## Explicitly Out of Scope

No multi-style support. Ever. Specifically, the product will not offer:

- anime mode
- Pixar / clean 3D mode
- flat vector / cartoon mode
- claymation variants, watercolor, comic, or any second style
- text-to-video generation as a user-facing feature
- general video editing (object removal, relighting, background swap)

If a future product wants another style, it is a separate specialized
model trained the same way, not a mode added to this one. Adding modes
would split the dataset, split the training rounds, and make this model
worse at its one job.

## Pretrained Models Are Only the Starting Point

Wan2.1-VACE-1.3B and FastWan2.1 are already-trained bases/teachers so
work starts fast (see `PRETRAINED_MODELS.md`). They are not the product.
The product is the specialized `inkfinity_anim` LoRA/control adapter
trained on top of them for this one conversion. A pretrained base that
can do many styles is fine as a foundation; the trained adapter narrows
it to one.

## Repeated Training Rounds (within 30 GPU hours)

The model gets trained multiple times on the same job, each round
fixing what evaluation exposed:

```text
Round 1 train (8h)  -> eval on unseen clips (part of 3h eval)
                    -> list failures: identity drift, flicker,
                       off-style frames, broken hands/faces
                    -> fix dataset: remove off-style pairs, add pairs
                       for the failing shot types, repair captions
Round 2 train (8h)  -> eval again on the same golden set
                    -> control-strength tuning (depth/pose/edge)
Final eval (3h)     -> ship only if success criteria pass
Reserve (3h)        -> failed runs / one extra short round if a single
                       failure mode dominates
```

Rules for every round:

- Same style, same trigger word `inkfinity_anim`, same style
  descriptors in every caption. Only subject/action/setting/camera
  words change between captions.
- Dataset rejects off-style clips before training, not after: any pair
  whose target frame drifts toward anime, glossy 3D, saturated color,
  hard outlines, or sunny lighting is removed (see `DATASET_PLAN.md`
  quality filters).
- Held-out test clips and the golden set never enter training, so each
  round is judged on unseen video.
- A round that does not improve golden-set scores is rolled back; the
  previous checkpoint stays the product.

## Director Model Scope

The ~1B director model also has one job: plan and QC this single
conversion. It detects cuts, locks characters, picks keyframes, writes
the `inkfinity_anim` instruction for each chunk, and flags flicker,
identity drift, and off-style output. It does not choose styles, write
stories, or direct other kinds of video.

## Why This Wins

- One style means every training clip reinforces the same rendering
  rules; nothing in the dataset contradicts anything else.
- Repeated rounds on one job beat one long run: failures become data.
- Customers buy a predictable result — "my video, in this exact
  animation style" — not a slot machine of styles.
- A 1.3B model can master one conversion. It cannot master animation.

— Inkfinity
