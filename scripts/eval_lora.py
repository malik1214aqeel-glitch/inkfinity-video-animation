#!/usr/bin/env python3
"""Eval the inkfinity_anim LoRA on UNSEEN prompts (FastWan + adapter).

Dry-run default. --run on Kaggle T4: loads FastWan (weights /tmp/models),
loads adapter (default /kaggle/working/lora_round1), generates one clip
per unseen prompt, writes clips + contact_sheet.jpg + eval_manifest.json
(score fields left null: score by eye vs STYLE_TARGET.md, never invent).
Optional --base-too generates same prompts without adapter for A/B.
torchao: ALWAYS force-uninstalled before diffusers/peft import, even
if it imports cleanly (peft incompatibility); never reinstalled
(see scripts/_runtime.py); --no-torchao-fix disables.
Examples:
  python3 scripts/eval_lora.py                 # dry-run plan
  python3 scripts/eval_lora.py --run --count 4
  python3 scripts/eval_lora.py --run --base-too --adapter /kaggle/working/lora_round1/checkpoint-000200
"""
from __future__ import annotations
import argparse, json, sys, time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from _runtime import contact_sheet, download_weights, enable_low_memory, heartbeat, load_adapter, ensure_ftfy, torchao_guard, write_traceback

REPO="FastVideo/FastWan2.1-T2V-1.3B-Diffusers"  # Apache-2.0
STYLE=("inkfinity_anim style, vertical 9:16 painterly storybook animation, detailed 2D "
 "illustration, matte gouache, soft watercolor washes, fine delicate ink contours, "
 "detailed fur and wool, muted fog grey charcoal pale cream dull olive palette, warm "
 "mustard accent, diffuse overcast light, atmospheric fog, cinematic composition, "
 "consistent character identity and markings, ")
NEGATIVE=("anime, Pixar, glossy 3D, photorealistic, clean vector, thick cartoon outlines, "
 "bright saturated colors, blue sky, polished plastic clay, chibi, changing face, "
 "changing markings, distorted animal anatomy, melted flock faces, morphing, flicker, "
 "text, watermark")
# Held-out subjects/compositions: none are dataset shot prompts verbatim.
UNSEEN=[
 ("fox_bridge","a red fox carrying a lantern across a stone bridge over a misty river at dawn, slow tracking shot"),
 ("owl_library","an old owl with round spectacles reading to three mice inside a hollow tree, warm window light, gentle push-in"),
 ("goat_cliff","a white mountain goat and kid on a foggy cliff path above a grey sea, aerial pull-back"),
 ("cat_market","a black cat weaving between market stalls in a foggy village square, low tracking shot"),
 ("horse_snow","a dark horse shaking snow from its mane beside a wooden fence, flock of sheep behind, close-up"),
 ("badger_rain","a badger mother guiding two cubs through rainy ferns toward a burrow, soft rain, side tracking"),
]

def parse_args():
    p=argparse.ArgumentParser(description="Eval LoRA on unseen prompts (dry-run unless --run).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--run",action="store_true",help="generate on Kaggle GPU")
    p.add_argument("--adapter",type=Path,default=Path("/kaggle/working/lora_round1"))
    p.add_argument("--output-dir",type=Path,default=Path("/kaggle/working/eval_lora"))
    p.add_argument("--download-dir",type=Path,default=Path("/tmp/models"))
    p.add_argument("--count",type=int,default=4,help="unseen prompts to run (1-6)")
    p.add_argument("--base-too",action="store_true",help="also generate no-adapter A/B clips")
    p.add_argument("--width",type=int,default=448); p.add_argument("--height",type=int,default=832)
    p.add_argument("--frames",type=int,default=49); p.add_argument("--fps",type=int,default=16)
    p.add_argument("--steps",type=int,default=3,help="FastWan distilled steps")
    p.add_argument("--guidance",type=float,default=1.0); p.add_argument("--seed-base",type=int,default=9000)
    p.add_argument("--force",action="store_true",help="regenerate existing clips")
    p.add_argument("--no-torchao-fix",action="store_true")
    p.add_argument("--error-file",type=Path,default=Path("/kaggle/working/eval_error.txt"))
    return p.parse_args()

def plan(args):
    prompts=UNSEEN[:max(1,min(args.count,len(UNSEEN)))]
    print(f"Eval plan: {len(prompts)} unseen prompts x {'2 (base+LoRA)' if args.base_too else '1 (LoRA)'}")
    for name,subj in prompts: print(f"  {name}: {STYLE+subj}")
    print(f"Adapter: {args.adapter}\nOutput: {args.output_dir} (+contact_sheet.jpg, eval_manifest.json)")
    print(f"{args.width}x{args.height} {args.frames}f @{args.fps}fps steps={args.steps}")
    if not args.run: print("\nDry-run only: nothing downloaded/generated.")
    return prompts

def generate(pipe,args,prompt,seed):
    import torch
    gen=torch.Generator(device="cuda").manual_seed(seed)
    with heartbeat(f"generate seed={seed}"):
        return pipe(prompt=prompt,negative_prompt=NEGATIVE,width=args.width,height=args.height,
            num_frames=args.frames,num_inference_steps=args.steps,guidance_scale=args.guidance,
            generator=gen).frames[0]

def run(args,prompts):
    print("torchao:",torchao_guard(not args.no_torchao_fix),flush=True)
    print("ftfy:",ensure_ftfy(),flush=True)
    import torch
    if not torch.cuda.is_available(): raise RuntimeError("CUDA unavailable; enable Kaggle GPU T4 x2")
    from diffusers import WanPipeline
    from diffusers.utils import export_to_video
    args.output_dir.mkdir(parents=True,exist_ok=True)
    weights=download_weights(REPO,args.download_dir)
    manifest={"adapter":str(args.adapter),"base_repo":REPO,"clips":[],"scores":None,
              "note":"score by eye vs STYLE_TARGET.md; null = unscored, never invent"}
    frame_lists,labels=[],[]
    variants=[("lora",True)]+([("base",False)] if args.base_too else [])
    # LoRA first (primary deliverable); base A/B needs a fresh pipe without adapter.
    for variant,use_adapter in sorted(variants,key=lambda v:0 if v[1] else 1):
        with heartbeat(f"load WanPipeline ({variant})"):
            pipe=WanPipeline.from_pretrained(str(weights),torch_dtype=torch.float16)
        if use_adapter:
            manifest["adapter_load"]=load_adapter(pipe,args.adapter)
            print("Adapter loaded:",manifest["adapter_load"].get("method"),flush=True)
        enable_low_memory(pipe)
        for i,(name,subj) in enumerate(prompts):
            out=args.output_dir/f"eval_{variant}_{name}.mp4"; seed=args.seed_base+i
            if out.exists() and not args.force:
                print(f"skip existing {out}",flush=True); frames=None
            else:
                t0=time.time(); frames=generate(pipe,args,STYLE+subj,seed)
                export_to_video(frames,str(out),fps=args.fps)
                print(f"saved {out} {out.stat().st_size}B in {time.time()-t0:.1f}s",flush=True)
                if variant=="lora": frame_lists.append(frames); labels.append(name)
            manifest["clips"].append({"variant":variant,"name":name,"prompt":STYLE+subj,
                "seed":seed,"file":str(out),"bytes":out.stat().st_size if out.exists() else 0})
        del pipe; torch.cuda.empty_cache()
    if frame_lists:
        sheet=contact_sheet(frame_lists,labels,args.output_dir/"contact_sheet.jpg")
        manifest["contact_sheet"]=str(sheet); print("Contact sheet:",sheet,flush=True)
    (args.output_dir/"eval_manifest.json").write_text(json.dumps(manifest,indent=2)+"\n")
    print("Eval done. Score contact sheet vs STYLE_TARGET.md (7/10 = dataset round2 baseline).")

def main():
    args=parse_args(); prompts=plan(args)
    if not args.run: return 0
    try: run(args,prompts); return 0
    except BaseException:
        write_traceback(args.error_file,args.output_dir/"eval_error.txt"); return 1
if __name__=="__main__": sys.exit(main())
