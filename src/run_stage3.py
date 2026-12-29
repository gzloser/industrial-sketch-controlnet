"""Stage 3: SD1.5 (Model A) vs SD1.5 + ControlNet-Canny (Model B).

Runs one model per process so that CPU memory is released between models.
All outputs stay under src.
"""
from __future__ import annotations

import argparse
import csv
import gc
import json
import os
import platform
import sys
import threading
import time
import traceback
from datetime import datetime
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent

def display_path(path):
    """Keep local directories out of shared metrics and status files."""
    path = Path(path).resolve()
    try:
        return path.relative_to(ROOT.parent).as_posix()
    except ValueError:
        return "external/" + path.name

DATASET = ROOT.parent / "data" / "Industrial_Sketch_Dataset"
SD_DIR = os.getenv("SD_DIR", str(ROOT.parent / "models/stable-diffusion-v1-5"))
CN_DIR = os.getenv("CN_DIR", str(ROOT.parent / "models/controlnet-canny"))

# ---------- memory monitor (Windows) ----------
import ctypes
from ctypes import wintypes

MB = 1024.0 * 1024.0


class MemoryStatusEx(ctypes.Structure):
    _fields_ = [
        ("dwLength", wintypes.DWORD), ("dwMemoryLoad", wintypes.DWORD),
        ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
        ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
        ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
        ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
    ]


class ProcessMemoryCounters(ctypes.Structure):
    _fields_ = [
        ("cb", ctypes.c_ulong), ("PageFaultCount", ctypes.c_ulong),
        ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
        ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t),
    ]


kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
psapi = ctypes.WinDLL("psapi", use_last_error=True)
kernel32.GetCurrentProcess.restype = ctypes.c_void_p
psapi.GetProcessMemoryInfo.argtypes = [
    ctypes.c_void_p, ctypes.POINTER(ProcessMemoryCounters), ctypes.c_ulong
]
psapi.GetProcessMemoryInfo.restype = ctypes.c_int


def sample_memory():
    ms = MemoryStatusEx()
    ms.dwLength = ctypes.sizeof(ms)
    if not kernel32.GlobalMemoryStatusEx(ctypes.byref(ms)):
        raise OSError(f"GlobalMemoryStatusEx failed: {ctypes.get_last_error()}")
    pmc = ProcessMemoryCounters()
    pmc.cb = ctypes.sizeof(pmc)
    have_proc = bool(psapi.GetProcessMemoryInfo(
        kernel32.GetCurrentProcess(), ctypes.byref(pmc), pmc.cb
    ))
    return {
        "total_phys_mb": round(ms.ullTotalPhys / MB, 1),
        "avail_phys_mb": round(ms.ullAvailPhys / MB, 1),
        "commit_total_mb": round(ms.ullTotalPageFile / MB, 1),
        "commit_avail_mb": round(ms.ullAvailPageFile / MB, 1),
        "mem_load_pct": round(ms.dwMemoryLoad, 1),
        "proc_ws_mb": round(pmc.WorkingSetSize / MB, 1) if have_proc else None,
        "proc_peak_ws_mb": round(pmc.PeakWorkingSetSize / MB, 1) if have_proc else None,
        "proc_private_mb": round(pmc.PagefileUsage / MB, 1) if have_proc else None,
        "proc_peak_private_mb": round(pmc.PeakPagefileUsage / MB, 1) if have_proc else None,
    }


LOW_PHYS_MB = 100.0
LOW_COMMIT_MB = 150.0
LOW_STREAK_LIMIT = 3

MON = {
    "samples": 0,
    "min_avail_phys_mb": None,
    "min_commit_avail_mb": None,
    "max_mem_load_pct": None,
    "max_proc_ws_mb": None,
    "max_proc_peak_ws_mb": None,
    "max_proc_private_mb": None,
    "max_proc_peak_private_mb": None,
    "guard_reason": None,
    "low_streak": 0,
}
ABORT = {"reason": None}
_stop_monitor = threading.Event()
_log_lock = threading.Lock()
LOG_FH = None


def log(msg: str) -> None:
    line = f"[{datetime.now():%Y-%m-%d %H:%M:%S}] {msg}"
    with _log_lock:
        print(line, flush=True)
        if LOG_FH is not None:
            LOG_FH.write(line + "\n")
            LOG_FH.flush()


def _tighten(key, value, mode):
    if value is None:
        return
    if MON[key] is None:
        MON[key] = value
    elif mode == "min":
        MON[key] = min(MON[key], value)
    else:
        MON[key] = max(MON[key], value)


def monitor_loop():
    last_beat = 0.0
    while not _stop_monitor.wait(1.0):
        try:
            m = sample_memory()
            MON["samples"] += 1
            _tighten("min_avail_phys_mb", m["avail_phys_mb"], "min")
            _tighten("min_commit_avail_mb", m["commit_avail_mb"], "min")
            _tighten("max_mem_load_pct", m["mem_load_pct"], "max")
            _tighten("max_proc_ws_mb", m["proc_ws_mb"], "max")
            _tighten("max_proc_peak_ws_mb", m["proc_peak_ws_mb"], "max")
            _tighten("max_proc_private_mb", m["proc_private_mb"], "max")
            _tighten("max_proc_peak_private_mb", m["proc_peak_private_mb"], "max")
            low = (
                m["avail_phys_mb"] < LOW_PHYS_MB
                or m["commit_avail_mb"] < LOW_COMMIT_MB
            )
            if low:
                MON["low_streak"] += 1
                if MON["low_streak"] >= LOW_STREAK_LIMIT and ABORT["reason"] is None:
                    ABORT["reason"] = (
                        f"sustained low memory: avail_phys={m['avail_phys_mb']}MB "
                        f"(guard<{LOW_PHYS_MB}MB) commit_avail={m['commit_avail_mb']}MB "
                        f"(guard<{LOW_COMMIT_MB}MB) for {MON['low_streak']}s"
                    )
                    MON["guard_reason"] = ABORT["reason"]
                    log("MEMORY GUARD TRIGGERED: " + ABORT["reason"])
            else:
                MON["low_streak"] = 0
            now = time.time()
            if now - last_beat >= 10:
                log(
                    f"[mem] avail_phys={m['avail_phys_mb']}MB "
                    f"commit_avail={m['commit_avail_mb']}MB load={m['mem_load_pct']}% "
                    f"proc_ws={m['proc_ws_mb']}MB proc_private={m['proc_private_mb']}MB"
                )
                last_beat = now
        except Exception as exc:
            log(f"[mem] sampler error: {exc!r}")


class MemoryGuardError(RuntimeError):
    pass


def check_guard():
    if ABORT["reason"]:
        raise MemoryGuardError(ABORT["reason"])


OOM_MARKERS = (
    "out of memory", "not enough memory", "cannot allocate memory", "could not allocate",
    "defaultcpuallocator", "paging file", "winerror 1455", "error 1455", "bad_alloc", "enomem",
)


def looks_like_oom(exc: BaseException) -> bool:
    if isinstance(exc, MemoryError):
        return True
    text = (repr(exc) + " " + str(exc)).lower()
    return any(marker in text for marker in OOM_MARKERS)


# ---------- dataset and generation ----------
def read_metadata():
    with open(DATASET / "Metadata.csv", "r", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    if len(rows) != 12:
        raise RuntimeError(f"expected 12 metadata rows, got {len(rows)}")
    return rows


def build_control_image(canny_path: Path, size: int) -> Image.Image:
    gray = Image.open(canny_path).convert("L")
    if gray.size != (size, size):
        gray = gray.resize((size, size), Image.LANCZOS)
    arr = np.array(gray)
    return Image.fromarray(np.stack([arr, arr, arr], axis=-1), mode="RGB")


def valid_output(path: Path, size: int) -> bool:
    try:
        with Image.open(path) as im:
            return im.size == (size, size)
    except Exception:
        return False


def configure_pipe(pipe, args):
    pipe.set_progress_bar_config(disable=True)
    if args.attention_slicing:
        try:
            pipe.enable_attention_slicing()
            log("attention slicing enabled")
        except Exception as exc:
            log(f"attention slicing unavailable: {exc!r}")
    if args.vae_slicing:
        try:
            pipe.vae.enable_slicing()
            log("VAE slicing enabled")
        except Exception as exc:
            log(f"VAE slicing unavailable: {exc!r}")


def load_pipe(model: str, args):
    import torch
    from diffusers import StableDiffusionPipeline, StableDiffusionControlNetPipeline, ControlNetModel

    t0 = time.time()
    if model == "A":
        log(f"loading Stable Diffusion 1.5 from SD_DIR")
        pipe = StableDiffusionPipeline.from_pretrained(
            SD_DIR, dtype=torch.float32, safety_checker=None, use_safetensors=True
        )
    else:
        log(f"loading ControlNet-Canny from CN_DIR")
        controlnet = ControlNetModel.from_pretrained(CN_DIR, dtype=torch.float32)
        log("loading SD1.5 + ControlNet pipeline")
        pipe = StableDiffusionControlNetPipeline.from_pretrained(
            SD_DIR, controlnet=controlnet, dtype=torch.float32,
            safety_checker=None, use_safetensors=True,
        )
    configure_pipe(pipe, args)
    log(f"pipeline loaded in {time.time() - t0:.1f}s")
    return pipe


def run_model(model: str, args):
    import torch

    output_root = Path(args.output_dir)
    if not output_root.is_absolute():
        output_root = ROOT / output_root
    model_dir = output_root / f"Model{model}"
    model_dir.mkdir(parents=True, exist_ok=True)
    status_path = output_root / f"status_Model{model}.json"

    rows = read_metadata()
    if args.ids:
        wanted = {x.strip() for x in args.ids.split(",") if x.strip()}
        rows = [r for r in rows if r["编号"] in wanted]
        if not rows:
            raise RuntimeError(f"no samples matched --ids {args.ids}")

    config = {
        "model": model,
        "model_label": "SD1.5" if model == "A" else "SD1.5+ControlNet-Canny",
        "size": args.size,
        "steps": args.steps,
        "guidance": args.guidance,
        "seed_override": args.seed,
        "controlnet_conditioning_scale": args.control_scale if model == "B" else None,
        "attention_slicing": args.attention_slicing,
        "vae_slicing": args.vae_slicing,
        "sd_dir": "SD_DIR" if os.getenv("SD_DIR") else display_path(SD_DIR),
        "controlnet_dir": ("CN_DIR" if os.getenv("CN_DIR") else display_path(CN_DIR)) if model == "B" else None,
        "dataset": display_path(DATASET),
        "ids": [r["编号"] for r in rows],
    }

    # keep already generated items if resuming
    previous = {}
    if status_path.exists():
        try:
            with open(status_path, "r", encoding="utf-8") as f:
                old = json.load(f)
            if old.get("config") == config:
                previous = {item["id"]: item for item in old.get("items", [])}
            else:
                log("existing status has a different config; not reusing its items")
        except Exception as exc:
            log(f"could not read previous status: {exc!r}")

    status = {
        "config": config,
        "started": datetime.now().isoformat(timespec="seconds"),
        "host": {
            "platform": platform.platform(),
            "python": sys.version.split()[0],
            "cpu_count": os.cpu_count(),
        },
        "items": [],
        "verdict": "running",
    }

    def save_status():
        status["monitor"] = dict(MON)
        status["finished"] = datetime.now().isoformat(timespec="seconds")
        tmp = status_path.with_suffix(".json.tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(status, f, ensure_ascii=False, indent=2, default=str)
        os.replace(tmp, status_path)

    log(f"MODEL {model} START dataset={display_path(DATASET)}")
    log(f"OUTPUT {display_path(model_dir)}")
    log("CONFIG " + json.dumps(config, ensure_ascii=False))
    baseline = sample_memory()
    log("BASELINE MEMORY " + json.dumps(baseline))
    status["baseline_memory"] = baseline
    save_status()

    t_start = time.time()
    try:
        pipe = load_pipe(model, args)
        check_guard()
        for row in rows:
            sid = row["编号"]
            stem = Path(row["Original路径"]).stem
            out_path = model_dir / f"{stem}_Model{model}.png"
            seed = int(args.seed) if args.seed is not None else int(row["随机种子"])
            prompt = row["提示词"]
            negative = row["负面提示词"]

            if (not args.overwrite) and valid_output(out_path, args.size):
                log(f"[{sid}] skip existing {out_path.name}")
                item = previous.get(sid)
                if item is None:
                    item = {
                        "id": sid, "category": row["零件类别"], "name_cn": row["零件名称"],
                        "stem": stem, "prompt": prompt, "negative_prompt": negative,
                        "seed": seed, "size": args.size, "steps": args.steps,
                        "guidance": args.guidance, "ok": True, "resumed": True,
                        "gen_sec": None, "output": display_path(out_path),
                    }
                else:
                    item["output"] = display_path(out_path)
                    item["resumed"] = True
                status["items"].append(item)
                save_status()
                continue

            log(f"[{sid}] generating {stem} model={model} size={args.size} steps={args.steps} seed={seed}")
            t0 = time.time()
            generator = torch.Generator(device="cpu").manual_seed(seed)
            with torch.inference_mode():
                if model == "A":
                    image = pipe(
                        prompt=prompt,
                        negative_prompt=negative,
                        width=args.size,
                        height=args.size,
                        num_inference_steps=args.steps,
                        guidance_scale=args.guidance,
                        generator=generator,
                    ).images[0]
                else:
                    control = build_control_image(DATASET / row["Canny路径"], args.size)
                    image = pipe(
                        prompt=prompt,
                        negative_prompt=negative,
                        image=control,
                        width=args.size,
                        height=args.size,
                        num_inference_steps=args.steps,
                        guidance_scale=args.guidance,
                        controlnet_conditioning_scale=args.control_scale,
                        control_guidance_start=0.0,
                        control_guidance_end=1.0,
                        generator=generator,
                    ).images[0]
            gen_sec = time.time() - t0
            image.save(out_path)
            arr = np.asarray(image.convert("RGB"))
            ok = bool(image.size == (args.size, args.size) and arr.std() > 5)
            item = {
                "id": sid, "category": row["零件类别"], "name_cn": row["零件名称"],
                "stem": stem, "prompt": prompt, "negative_prompt": negative,
                "seed": seed, "size": args.size, "steps": args.steps,
                "guidance": args.guidance,
                "controlnet_conditioning_scale": args.control_scale if model == "B" else None,
                "output": display_path(out_path),
                "original": display_path(DATASET / row["Original路径"]),
                "canny": display_path(DATASET / row["Canny路径"]) if model == "B" else None,
                "gen_sec": round(gen_sec, 1),
                "mean_pixel": round(float(arr.mean()), 1),
                "std_pixel": round(float(arr.std()), 1),
                "ok": ok,
                "resumed": False,
                "memory_after": sample_memory(),
            }
            status["items"].append(item)
            log(
                f"[{sid}] done time={gen_sec:.1f}s size={image.size} "
                f"mean={arr.mean():.1f} std={arr.std():.1f} ok={ok} -> {out_path.name}"
            )
            save_status()
            del image, arr, generator
            gc.collect()
            check_guard()

        ok_all = all(bool(item.get("ok")) for item in status["items"]) and len(status["items"]) == len(rows)
        status["verdict"] = "ok" if ok_all else "failed"
        if not ok_all:
            raise RuntimeError("one or more items reported ok=false")
    except MemoryGuardError as exc:
        status["verdict"] = "memory_guard_stopped"
        status["error"] = repr(exc)
        log("STOPPED (memory guard): " + repr(exc))
        raise
    except Exception as exc:
        oom = looks_like_oom(exc)
        status["verdict"] = "oom_stopped" if oom else "failed"
        status["error"] = repr(exc)
        status["is_oom"] = oom
        log("STOPPED: " + repr(exc))
        log(traceback.format_exc())
        raise
    finally:
        status["monitor"] = dict(MON)
        status["total_sec"] = round(time.time() - t_start, 1)
        status["finished"] = datetime.now().isoformat(timespec="seconds")
        save_status()
        log("FINAL MEMORY MONITOR " + json.dumps(dict(MON)))
        log(f"VERDICT {status.get('verdict')} total_sec={status.get('total_sec')} items={len(status['items'])}")


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model", choices=["A", "B"], required=True)
    p.add_argument("--size", type=int, default=512)
    p.add_argument("--steps", type=int, default=12)
    p.add_argument("--guidance", type=float, default=7.5)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--control-scale", type=float, default=1.0)
    p.add_argument("--ids", default="")
    p.add_argument("--output-dir", default="")
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--attention-slicing", action="store_true")
    p.add_argument("--vae-slicing", action="store_true", default=True)
    p.add_argument("--no-vae-slicing", dest="vae_slicing", action="store_false")
    return p.parse_args()


def main():
    global LOG_FH
    args = parse_args()
    if not args.output_dir:
        args.output_dir = f"Generated/{args.size}_s{args.steps}"
    out_root = Path(args.output_dir)
    if not out_root.is_absolute():
        out_root = ROOT / out_root
    out_root.mkdir(parents=True, exist_ok=True)
    log_name = f"run_log_Model{args.model}.txt"
    if (out_root / log_name).exists() and not args.overwrite:
        # do not clobber the log of an earlier attempt; append a separator
        LOG_FH = open(out_root / log_name, "a", encoding="utf-8")
        LOG_FH.write("\n" + "=" * 80 + "\n")
    else:
        LOG_FH = open(out_root / log_name, "w", encoding="utf-8")
    log(f"Model {args.model}")
    monitor = threading.Thread(target=monitor_loop, name="mem-monitor", daemon=True)
    monitor.start()
    exit_code = 0
    try:
        run_model(args.model, args)
    except MemoryGuardError:
        exit_code = 2
    except Exception as exc:
        exit_code = 2 if looks_like_oom(exc) else 1
    finally:
        _stop_monitor.set()
        if monitor.is_alive():
            monitor.join(timeout=5)
        log(f"EXITING code={exit_code}")
        if LOG_FH is not None:
            LOG_FH.close()
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
