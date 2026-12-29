"""Shared Kaggle runtime guards for Inkfinity entrypoints.

torchao note: Kaggle torchao can import cleanly yet still be
incompatible with peft (attach_lora version check). We never use
torchao and never reinstall it. Before diffusers/peft is imported in
this process, ALWAYS force `pip uninstall -y torchao` — no import
probe, no "imports cleanly" exemption. Pass --no-torchao-fix only to
deliberately disable this guard.
"""
from __future__ import annotations
import json, subprocess, sys, threading, time, traceback
from contextlib import contextmanager
from pathlib import Path

@contextmanager
def heartbeat(label: str, interval: float = 2.0):
    print(f"[heartbeat] {label}: start", flush=True); t0=time.time(); stop=threading.Event()
    def beat():
        while not stop.wait(interval): print(f"[heartbeat] {label}: {time.time()-t0:.0f}s elapsed", flush=True)
    th=threading.Thread(target=beat,daemon=True); th.start()
    try: yield
    finally:
        stop.set(); th.join(timeout=3)
        print(f"[heartbeat] {label}: done in {time.time()-t0:.1f}s", flush=True)

def torchao_guard(enabled: bool = True) -> str:
    """Force-uninstall torchao before diffusers/peft import.

    torchao may import cleanly and still break peft, so probing is not
    enough: always run pip uninstall -y torchao (a no-op success when
    absent) and never reinstall it.
    """
    if not enabled: return "disabled (--no-torchao-fix)"
    print("Forcing torchao removal before diffusers/peft "
          "(imports-cleanly torchao still breaks peft): "
          "pip uninstall -y torchao", flush=True)
    with heartbeat("pip uninstall -y torchao"):
        r=subprocess.run([sys.executable,"-m","pip","uninstall","-y","torchao"],
                         capture_output=True,text=True,timeout=600)
    if r.returncode != 0:
        raise RuntimeError("torchao uninstall failed; run manually: "
                           "pip uninstall -y torchao\n"+(r.stderr or r.stdout)[-2000:])
    return "torchao force-uninstalled (never reinstalled)"

def write_traceback(error_file: Path, extra: Path|None=None) -> str:
    tb=traceback.format_exc()
    for dest in {error_file, extra} - {None}:
        try:
            dest.parent.mkdir(parents=True,exist_ok=True); dest.write_text(tb,encoding="utf-8")
            print(f"FULL TRACEBACK: {dest}",flush=True)
        except Exception as exc: print(f"could not write {dest}: {exc}",flush=True)
    print("--- traceback tail ---",flush=True); print("\n".join(tb.splitlines()[-80:]),flush=True)
    return tb

def download_weights(repo: str, download_dir: Path) -> Path:
    from huggingface_hub import snapshot_download
    dest=download_dir/repo.split("/")[-1]; dest.mkdir(parents=True,exist_ok=True)
    with heartbeat(f"snapshot_download {repo} -> {dest}"):
        snapshot_download(repo_id=repo,local_dir=str(dest))
    return dest

def enable_low_memory(pipe) -> None:
    pipe.enable_model_cpu_offload()  # pipe.to('cuda') OOMs on T4 (verified)
    vae=getattr(pipe,"vae",None)
    for name in ("enable_tiling","enable_slicing"):
        fn=getattr(vae,name,None)
        if callable(fn): fn()
    for name in ("enable_vae_tiling","enable_vae_slicing"):
        fn=getattr(pipe,name,None)
        if callable(fn): fn()

def adapter_info(adapter: Path) -> dict:
    info={"path":str(adapter),"exists":adapter.is_dir(),"files":[]}
    if adapter.is_dir():
        info["files"]=sorted(p.name for p in adapter.iterdir() if p.is_file())
        cfg=adapter/"adapter_config.json"
        if cfg.is_file():
            try:
                c=json.loads(cfg.read_text()); info["config"]={k:c.get(k) for k in
                    ("r","lora_alpha","target_modules","base_model_name_or_path","task_type")}
            except Exception as exc: info["config_error"]=repr(exc)
    return info

def load_adapter(pipe, adapter: Path) -> dict:
    """Load peft adapter onto pipe.transformer; exact error if incompatible."""
    info=adapter_info(adapter)
    if not info["exists"]: raise FileNotFoundError(f"adapter dir missing: {adapter}")
    if not any(n.startswith("adapter_model") for n in info["files"]):
        raise FileNotFoundError(f"no adapter_model.* in {adapter}: {info['files']}")
    errors=[]
    # Preferred: diffusers native loader (handles offload hooks).
    try:
        with heartbeat(f"load_lora_weights {adapter}"):
            pipe.load_lora_weights(str(adapter))
        return {**info,"loaded":True,"method":"pipe.load_lora_weights"}
    except Exception as exc: errors.append(f"pipe.load_lora_weights: {type(exc).__name__}: {exc}")
    try:
        from peft import PeftModel
        with heartbeat(f"PeftModel.from_pretrained {adapter}"):
            pipe.transformer=PeftModel.from_pretrained(pipe.transformer,str(adapter))
        return {**info,"loaded":True,"method":"peft.PeftModel(transformer)","native_error":errors[0]}
    except Exception as exc:
        errors.append(f"peft.PeftModel: {type(exc).__name__}: {exc}")
        raise RuntimeError("adapter incompatible with this transformer:\n"+"\n".join(errors)) from exc

def contact_sheet(frame_lists, labels, dest: Path, thumb=(224,416)) -> Path:
    from PIL import Image, ImageDraw
    cols=len(frame_lists); rows=3
    sheet=Image.new("RGB",(cols*thumb[0],rows*(thumb[1]+22)),"white"); d=ImageDraw.Draw(sheet)
    for c,frames in enumerate(frame_lists):
        picks=[frames[0],frames[len(frames)//2],frames[-1]]
        for r,fr in enumerate(picks):
            im=fr.convert("RGB").resize(thumb); sheet.paste(im,(c*thumb[0],r*(thumb[1]+22)+22))
        d.text((c*thumb[0]+4,4),labels[c][:34],fill="black")
    dest.parent.mkdir(parents=True,exist_ok=True); sheet.save(dest,quality=88); return dest
