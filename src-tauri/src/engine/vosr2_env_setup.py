# -*- coding: utf-8 -*-
"""
Vectra VOSR 2.0 portable Python + PyTorch CUDA runtime installer.
Invoked automatically when a user clicks "Install Python + CUDA Runtime" in Vectra.
"""
from __future__ import annotations

import argparse
import re
import shutil
import subprocess
import sys
import urllib.request
from pathlib import Path

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace", line_buffering=True)
    sys.stderr.reconfigure(encoding="utf-8", errors="replace", line_buffering=True)
except Exception:
    pass

GETPIP_URL = "https://bootstrap.pypa.io/get-pip.py"
GETPIP_MIRROR = "https://mirrors.aliyun.com/pypi/get-pip.py"
TSINGHUA_PYPI = "https://pypi.tuna.tsinghua.edu.cn/simple"

DRIVER_TABLE = [
    (570, "cu128"),
    (560, "cu126"),
    (551, "cu124"),
    (531, "cu121"),
    (522, "cu118"),
]


def emit(pct: int, msg: str) -> None:
    print(f"VECTRA_ENV_PROGRESS|{pct}|{msg}", flush=True)


def detect_gpu_and_driver() -> tuple[str | None, int | None]:
    smi = shutil.which("nvidia-smi")
    if not smi:
        for cand in (
            r"C:\Windows\System32\nvidia-smi.exe",
            r"C:\Program Files\NVIDIA Corporation\NVSMI\nvidia-smi.exe",
        ):
            if Path(cand).is_file():
                smi = cand
                break
    if not smi:
        return (None, None)
    try:
        out = subprocess.check_output(
            [smi, "--query-gpu=name,driver_version", "--format=csv,noheader"],
            text=True,
            timeout=10,
            stderr=subprocess.DEVNULL,
        ).strip()
        line = out.splitlines()[0]
        parts = [p.strip() for p in line.split(",")]
        name = parts[0] if parts else None
        drv = None
        if len(parts) >= 2:
            m = re.match(r"(\d+)", parts[1])
            if m:
                drv = int(m.group(1))
        return (name, drv)
    except Exception:
        return (None, None)


def recommend_cuda(name: str | None, driver: int | None) -> str:
    if name and re.search(r"RTX\s*50\d{2}|B100|B200|Blackwell", name, re.I):
        return "cu128"
    if driver is not None:
        for min_drv, tag in DRIVER_TABLE:
            if driver >= min_drv:
                return tag
    if name:
        return "cu124"
    return "cpu"


def enable_embedded_site(py_dir: Path) -> None:
    for pth in py_dir.glob("python*._pth"):
        txt = pth.read_text(encoding="utf-8", errors="replace")
        new_txt = re.sub(r"^\s*#\s*import\s+site\s*$", "import site", txt, flags=re.M)
        if "import site" not in new_txt:
            new_txt = new_txt.rstrip() + "\nimport site\n"
        pth.write_text(new_txt, encoding="utf-8")


def download_file(urls: list[str], dest: Path) -> None:
    last_err = None
    for url in urls:
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Vectra/2.5"})
            with urllib.request.urlopen(req, timeout=30) as resp:
                dest.write_bytes(resp.read())
            return
        except Exception as exc:
            last_err = exc
    raise RuntimeError(f"下载失败: {last_err}")


def run_pip(pyexe: Path, args: list[str]) -> int:
    # Inherit both streams. The Rust parent drains them concurrently and
    # enforces the overall installation deadline for this process tree.
    proc = subprocess.run([str(pyexe), "-m", "pip", "--timeout", "60", *args], check=False)
    return proc.returncode


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--python-dir", required=True)
    ap.add_argument("--mirror", default="cn", choices=("cn", "global"))
    args = ap.parse_args()

    py_dir = Path(args.python_dir).resolve()
    pyexe = py_dir / "python.exe"
    if not pyexe.is_file():
        print(f"未找到 {pyexe}", file=sys.stderr)
        return 2

    emit(18, "配置便携 Python site-packages...")
    enable_embedded_site(py_dir)

    emit(22, "安装 pip 包管理器...")
    has_pip = subprocess.run([str(pyexe), "-m", "pip", "--version"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=30).returncode == 0
    if not has_pip:
        get_pip = py_dir / "_get_pip.py"
        urls = [GETPIP_MIRROR, GETPIP_URL] if args.mirror == "cn" else [GETPIP_URL, GETPIP_MIRROR]
        download_file(urls, get_pip)
        pip_cmd = [str(pyexe), str(get_pip), "--no-warn-script-location"]
        if args.mirror == "cn":
            pip_cmd += ["-i", TSINGHUA_PYPI]
        try:
            rc = subprocess.run(pip_cmd, check=False, timeout=600).returncode
        finally:
            get_pip.unlink(missing_ok=True)
        if rc != 0:
            return rc

    gpu_name, drv = detect_gpu_and_driver()
    cuda_tag = recommend_cuda(gpu_name, drv)
    emit(32, f"检测到显卡: {gpu_name or '未检测到 N 卡'}，正在安装 PyTorch ({cuda_tag})...")

    torch_index = (
        "https://download.pytorch.org/whl/cpu"
        if cuda_tag == "cpu"
        else f"https://download.pytorch.org/whl/{cuda_tag}"
    )
    rc = run_pip(
        pyexe,
        ["install", "--no-cache-dir", "--no-warn-script-location", "torch", "--index-url", torch_index],
    )
    if rc != 0:
        return rc

    emit(82, "安装 numpy / Pillow / safetensors...")
    deps = ["install", "--no-cache-dir", "--no-warn-script-location", "numpy", "pillow", "safetensors"]
    if args.mirror == "cn":
        rc = run_pip(pyexe, deps + ["-i", TSINGHUA_PYPI])
        if rc != 0:
            rc = run_pip(pyexe, deps)
    else:
        rc = run_pip(pyexe, deps)
    if rc != 0:
        return rc

    emit(95, "验证 PyTorch 与 CUDA 环境...")
    rc = subprocess.run(
        [str(pyexe), "-c", "import torch, numpy, PIL, safetensors; print('OK', torch.__version__, torch.cuda.is_available())"],
        check=False,
        timeout=120,
    ).returncode
    if rc == 0:
        emit(100, "VOSR 2.0 Python 运行环境部署完成")
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
