# -*- coding: utf-8 -*-
"""
Vectra VOSR 2.0 inference worker (one-shot & persistent JSON-lines server).
Runs inside an isolated/portable Python + PyTorch CUDA environment alongside
vosr2_standalone.py (Apache-2.0).
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
from pathlib import Path

_SCRIPT_DIR = str(Path(__file__).resolve().parent)
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace", line_buffering=True)
    sys.stderr.reconfigure(encoding="utf-8", errors="replace", line_buffering=True)
except Exception:
    pass


def resolve_tiles(low_vram: str = "auto") -> tuple[int, int]:
    mode = str(low_vram or "auto").lower()
    if mode in ("true", "1", "low"):
        return (256, 384)
    if mode in ("false", "0", "high"):
        return (512, 1024)
    try:
        import torch
        if torch.cuda.is_available():
            gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
            if gb <= 6.5:
                return (256, 384)
            if gb <= 9.5:
                return (384, 512)
            return (512, 1024)
    except Exception:
        pass
    return (384, 512)


def _free_vram(pipe_holder: list) -> None:
    if pipe_holder:
        pipe_holder.clear()
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()
    except Exception:
        pass


def _emit_json_progress(stage: str, done: int, total: int) -> None:
    try:
        print(
            json.dumps(
                {
                    "progress": True,
                    "stage": str(stage),
                    "done": int(done),
                    "total": int(total),
                },
                ensure_ascii=False,
            ),
            flush=True,
        )
    except Exception:
        pass


def run_single(
    in_path: str,
    out_path: str,
    models_root: str,
    upscale: int = 4,
    low_vram: str = "auto",
    pipe_holder: list | None = None,
    loaded_root_holder: list | None = None,
) -> dict:
    from PIL import Image
    import vosr2_standalone

    t0 = time.perf_counter()
    scale = 2 if int(upscale) == 2 else 4
    tile_size, vae_tile = resolve_tiles(low_vram)
    models_root = str(Path(models_root).resolve())

    pipeline = None
    if pipe_holder is not None and loaded_root_holder is not None:
        if pipe_holder and loaded_root_holder and loaded_root_holder[0] == models_root:
            pipeline = pipe_holder[0]
        else:
            _free_vram(pipe_holder)
            loaded_root_holder.clear()
            vosr2_standalone.set_progress_hook(_emit_json_progress)
            try:
                pipeline = vosr2_standalone.load_pipeline(
                    models_root=models_root,
                    dtype="auto",
                    offload_mode="auto",
                )
            finally:
                vosr2_standalone.set_progress_hook(None)
            pipe_holder.append(pipeline)
            loaded_root_holder.append(models_root)
    else:
        vosr2_standalone.set_progress_hook(_emit_json_progress)
        try:
            pipeline = vosr2_standalone.load_pipeline(
                models_root=models_root,
                dtype="auto",
                offload_mode="auto",
            )
        finally:
            vosr2_standalone.set_progress_hook(None)

    _emit_json_progress("vae_encode", 0, 1)
    with Image.open(in_path) as im:
        rgb = im.convert("RGB")
        # noise_scale=0.0 eliminates flat-region diffusion speckle for clean vectorization.
        out_img = vosr2_standalone.upscale_pil(
            rgb,
            upscale=scale,
            tile_size=tile_size,
            tile_overlap=64,
            vae_tile_size=vae_tile,
            vae_tile_overlap=128,
            seed=42,
            color_alignment="wavelet",
            dtype="auto",
            models_root=models_root,
            noise_scale=0.0,
            pipeline=pipeline,
            progress=_emit_json_progress,
        )

    _emit_json_progress("save", 1, 1)
    out_w, out_h = out_img.size
    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_img.save(out_p, format="PNG")
    out_img.close()

    if pipe_holder is None:
        del pipeline
        _free_vram([])

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)
    return {
        "ok": True,
        "out_w": out_w,
        "out_h": out_h,
        "scale": scale,
        "elapsed_ms": elapsed_ms,
    }


def serve_loop() -> int:
    pipe_holder: list = []
    loaded_root_holder: list = []
    # Ready handshake
    print(json.dumps({"ready": True}), flush=True)
    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
        except Exception as exc:
            print(json.dumps({"ok": False, "error": f"invalid json: {exc}"}), flush=True)
            continue

        cmd = req.get("cmd", "upscale")
        if cmd == "ping":
            print(json.dumps({"ok": True, "loaded": bool(pipe_holder)}), flush=True)
        elif cmd == "unload":
            _free_vram(pipe_holder)
            loaded_root_holder.clear()
            print(json.dumps({"ok": True, "unloaded": True}), flush=True)
        elif cmd == "quit":
            _free_vram(pipe_holder)
            loaded_root_holder.clear()
            print(json.dumps({"ok": True, "bye": True}), flush=True)
            break
        elif cmd == "upscale":
            try:
                res = run_single(
                    in_path=req["in_path"],
                    out_path=req["out_path"],
                    models_root=req["models_root"],
                    upscale=int(req.get("upscale", 4)),
                    low_vram=str(req.get("low_vram", "auto")),
                    pipe_holder=pipe_holder,
                    loaded_root_holder=loaded_root_holder,
                )
                print(json.dumps(res, ensure_ascii=False), flush=True)
            except Exception as exc:
                print(
                    json.dumps({"ok": False, "error": f"{type(exc).__name__}: {exc}"}, ensure_ascii=False),
                    flush=True,
                )
        else:
            print(json.dumps({"ok": False, "error": f"unknown cmd: {cmd}"}), flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Vectra VOSR 2.0 Worker")
    ap.add_argument("--serve", action="store_true", help="Run persistent JSON-lines server")
    ap.add_argument("-i", "--input", default="")
    ap.add_argument("-o", "--output", default="")
    ap.add_argument("-m", "--models-root", default="")
    ap.add_argument("-u", "--upscale", type=int, default=4)
    ap.add_argument("--low-vram", default="auto")
    args = ap.parse_args()

    if args.serve:
        return serve_loop()

    if not args.input or not args.output or not args.models_root:
        print(json.dumps({"ok": False, "error": "missing -i / -o / -m"}), flush=True)
        return 2
    try:
        res = run_single(
            in_path=args.input,
            out_path=args.output,
            models_root=args.models_root,
            upscale=args.upscale,
            low_vram=args.low_vram,
        )
        print(json.dumps(res, ensure_ascii=False), flush=True)
        return 0
    except Exception as exc:
        print(json.dumps({"ok": False, "error": f"{type(exc).__name__}: {exc}"}, ensure_ascii=False), flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
