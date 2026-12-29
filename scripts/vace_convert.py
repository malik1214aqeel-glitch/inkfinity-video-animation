#!/usr/bin/env python3
"""Convert source video -> inkfinity_anim animation (Wan2.1-VACE-1.3B diffusers).

Visuals ONLY: original voice/music is preserved untouched by muxing the
source audio stream back with ffmpeg (-c:a copy, trimmed to output).
Dry-run default. --run on Kaggle T4: weights to /tmp/models, CPU offload
+ VAE tiling/slicing, heartbeat prints, full traceback file on failure.
Adapter: loaded onto VACE transformer if compatible; exact incompatibility
is written to vace_report.json (+traceback file) and, unless
--adapter-required, conversion continues on base VACE clearly labelled.
If incompatible, retrain train_lora.py against VACE weights.
Base repo: Wan-AI/Wan2.1-VACE-1.3B-diffusers (official Diffusers-format
repo with model_index.json). The non-diffusers Wan-AI/Wan2.1-VACE-1.3B
repo has no model_index.json and cannot load WanVACEPipeline; it is
never used as a fallback.
torchao: ALWAYS force-uninstalled before diffusers/peft import, even
if it imports cleanly (peft incompatibility); never reinstalled
(scripts/_runtime.py); --no-torchao-fix disables.
Examples:
  python3 scripts/vace_convert.py --input-video /kaggle/working/source.mp4
  python3 scripts/vace_convert.py --run --input-video /kaggle/working/source.mp4 \
      --adapter /kaggle/working/lora_round1 --adapter-required
"""
from __future__ import annotations
import argparse, json, shutil, subprocess, sys, time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from _runtime import adapter_info, download_weights, enable_low_memory, heartbeat, load_adapter, ensure_ftfy, torchao_guard, write_traceback
from eval_lora import NEGATIVE, STYLE

REPO="Wan-AI/Wan2.1-VACE-1.3B-diffusers"  # official, model_index.json, Apache-2.0
DEFAULT_PROMPT=STYLE+"convert this video into the same animation style, preserve motion, camera, identity, clothes and background layout"

def parse_args():
    p=argparse.ArgumentParser(description="VACE video->animation conversion (dry-run unless --run).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--run",action="store_true",help="convert on Kaggle GPU")
    p.add_argument("--input-video",type=Path,default=Path("/kaggle/working/source.mp4"),
                   help="own/licensed source clip; audio preserved untouched")
    p.add_argument("--output",type=Path,default=Path("/kaggle/working/output/vace_convert.mp4"))
    p.add_argument("--adapter",type=Path,default=Path("/kaggle/working/lora_round1"))
    p.add_argument("--no-adapter",action="store_true",help="base VACE only")
    p.add_argument("--adapter-required",action="store_true",
                   help="fail if adapter incompatible (default: report exact + base fallback)")
    p.add_argument("--download-dir",type=Path,default=Path("/tmp/models"))
    p.add_argument("--model-repo",default=REPO,help="Diffusers-format VACE repo (must contain model_index.json)")
    p.add_argument("--prompt",default=DEFAULT_PROMPT); p.add_argument("--negative-prompt",default=NEGATIVE)
    p.add_argument("--width",type=int,default=448); p.add_argument("--height",type=int,default=832)
    p.add_argument("--frames",type=int,default=49,help="chunk frames (33/49/81)")
    p.add_argument("--fps",type=int,default=16); p.add_argument("--steps",type=int,default=20)
    p.add_argument("--guidance",type=float,default=5.0); p.add_argument("--seed",type=int,default=42)
    p.add_argument("--no-torchao-fix",action="store_true")
    p.add_argument("--error-file",type=Path,default=Path("/kaggle/working/vace_error.txt"))
    return p.parse_args()

def probe(path: Path) -> dict:
    if not shutil.which("ffprobe") or not path.exists(): return {}
    r=subprocess.run(["ffprobe","-v","error","-show_entries",
        "stream=codec_type,codec_name,width,height,r_frame_rate:format=duration",
        "-of","json",str(path)],capture_output=True,text=True)
    try: return json.loads(r.stdout)
    except Exception: return {"probe_error":r.stderr[-500:]}

def load_frames(path,width,height,max_frames):
    import imageio.v3 as iio
    from PIL import Image
    frames=[]
    for frame in iio.imiter(path):
        frames.append(Image.fromarray(frame).convert("RGB").resize((width,height)))
        if len(frames)>=max_frames: break
    if not frames: raise RuntimeError(f"no frames read from {path}")
    return frames

def mux_original_audio(visual: Path, source: Path, output: Path, duration: float) -> dict:
    """Copy source audio untouched; never generate/edit voice or music."""
    info=probe(source); has_audio=any(s.get("codec_type")=="audio" for s in info.get("streams",[]))
    if not has_audio:
        shutil.copyfile(visual,output); return {"audio":"none in source; silent output"}
    cmd=["ffmpeg","-y","-i",str(visual),"-i",str(source),"-map","0:v:0","-map","1:a:0",
         "-c:v","copy","-c:a","copy","-t",f"{duration:.3f}","-shortest",str(output)]
    with heartbeat("ffmpeg mux original audio (-c:a copy)"):
        r=subprocess.run(cmd,capture_output=True,text=True)
    if r.returncode!=0: raise RuntimeError("ffmpeg audio mux failed:\n"+r.stderr[-2000:])
    return {"audio":"original stream copied untouched (-c:a copy)","ffmpeg":" ".join(cmd)}

def run(args):
    print("torchao:",torchao_guard(not args.no_torchao_fix),flush=True)
    print("ftfy:",ensure_ftfy(),flush=True)
    if not args.input_video.exists(): raise FileNotFoundError(f"source video missing: {args.input_video}")
    import torch
    if not torch.cuda.is_available(): raise RuntimeError("CUDA unavailable; enable Kaggle GPU T4 x2")
    try: from diffusers import WanVACEPipeline
    except ImportError as exc: raise RuntimeError(
        "diffusers build has no WanVACEPipeline; pip install -U 'diffusers>=0.35'") from exc
    from diffusers.utils import export_to_video
    args.output.parent.mkdir(parents=True,exist_ok=True)
    report={"base_repo":args.model_repo,"input":str(args.input_video),"output":str(args.output),
            "input_probe":probe(args.input_video),"visuals_only":True}
    weights=download_weights(args.model_repo,args.download_dir)
    if not (weights/"model_index.json").is_file():
        raise RuntimeError(
            f"VACE weights at {weights} from {args.model_repo} have no "
            "model_index.json, so WanVACEPipeline cannot load them. "
            "Use the official Diffusers-format repo "
            "Wan-AI/Wan2.1-VACE-1.3B-diffusers. No fallback to the "
            "non-diffusers Wan-AI/Wan2.1-VACE-1.3B repo.")
    with heartbeat("load WanVACEPipeline"):
        pipe=WanVACEPipeline.from_pretrained(str(weights),torch_dtype=torch.float16)
    if args.no_adapter: report["adapter"]={"loaded":False,"reason":"--no-adapter"}
    else:
        try:
            report["adapter"]=load_adapter(pipe,args.adapter)
            print("Adapter loaded into VACE:",report["adapter"].get("method"),flush=True)
        except Exception as exc:
            report["adapter"]={**adapter_info(args.adapter),"loaded":False,
                               "exact_error":f"{type(exc).__name__}: {exc}"}
            print("ADAPTER INCOMPATIBLE (exact):",report["adapter"]["exact_error"],flush=True)
            if args.adapter_required: raise
            print("Continuing BASE VACE only (labelled in report). Retrain LoRA on VACE weights.",flush=True)
    enable_low_memory(pipe)
    source=load_frames(args.input_video,args.width,args.height,args.frames)
    gen=torch.Generator(device="cuda").manual_seed(args.seed); t0=time.time()
    with heartbeat(f"VACE convert {len(source)}f"):
        result=pipe(prompt=args.prompt,negative_prompt=args.negative_prompt,video=source,
            width=args.width,height=args.height,num_frames=len(source),
            num_inference_steps=args.steps,guidance_scale=args.guidance,generator=gen)
    frames=result.frames[0]; visual=args.output.with_suffix(".visual.mp4")
    export_to_video(frames,str(visual),fps=args.fps)
    duration=len(frames)/args.fps
    report.update({"frames":len(frames),"fps":args.fps,"duration_s":duration,
                   "seconds":round(time.time()-t0,1),
                   **mux_original_audio(visual,args.input_video,args.output,duration)})
    report["output_bytes"]=args.output.stat().st_size
    (args.output.parent/"vace_report.json").write_text(json.dumps(report,indent=2)+"\n")
    print(f"Saved {args.output} ({report['output_bytes']}B, {len(frames)}f, {duration:.2f}s, "
          f"adapter_loaded={report['adapter'].get('loaded')})",flush=True)

def main():
    args=parse_args()
    print(f"VACE plan: {args.input_video} -> {args.output}\nBase repo: {args.model_repo} (model_index.json required)\nAdapter: "
          f"{'none' if args.no_adapter else args.adapter} (required={args.adapter_required})\n"
          f"{args.width}x{args.height} {args.frames}f @{args.fps}fps steps={args.steps}; "
          "visuals only, original audio copied untouched.")
    if not args.run: print("\nDry-run only: nothing downloaded/converted."); return 0
    try: run(args); return 0
    except BaseException:
        write_traceback(args.error_file,args.output.parent/"vace_error.txt"); return 1
if __name__=="__main__": sys.exit(main())
