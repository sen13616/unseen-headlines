"""Machine and software facts for the run log (no keys, no user names, no hostnames)."""

from __future__ import annotations

import importlib.metadata as md
import platform
import subprocess
import sys

from showdown.common import ROOT

PACKAGES = ["anthropic", "google-genai", "ollama", "transformers", "torch", "vadersentiment",
            "numpy", "pandas", "httpx"]


def _run(cmd: list[str]) -> str | None:
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=20, cwd=ROOT,
                             encoding="utf-8", errors="replace")
    except (FileNotFoundError, subprocess.TimeoutExpired, OSError):
        return None
    return out.stdout.strip() if out.returncode == 0 else None


def git_state() -> dict:
    commit = _run(["git", "rev-parse", "HEAD"])
    status = _run(["git", "status", "--porcelain", "--untracked-files=no"])
    return {"commit": commit, "dirty": bool(status) if status is not None else None}


def environment() -> dict:
    versions = {}
    for p in PACKAGES:
        try:
            versions[p] = md.version(p)
        except md.PackageNotFoundError:
            versions[p] = None
    return {
        "os": platform.system(),
        "os_release": platform.release(),
        "os_version": platform.version(),
        "machine": platform.machine(),
        "processor": platform.processor() or None,
        "python": sys.version.split()[0],
        "packages": versions,
        "git": git_state(),
    }


def nvidia_smi() -> dict:
    """Driver version and GPU name from nvidia-smi (ships with the NVIDIA driver on Windows)."""
    out = _run(["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"])
    if not out:
        return {"available": False}
    name, driver, mem = [x.strip() for x in out.splitlines()[0].split(",")]
    return {"available": True, "name": name, "driver_version": driver, "memory_total": mem}


def torch_device_info(device: str) -> dict:
    import torch

    info: dict = {
        "device": device,
        "torch": torch.__version__,
        "torch_cuda_build": torch.version.cuda,
        "cuda_available": torch.cuda.is_available(),
    }
    if device == "cuda":
        idx = torch.cuda.current_device()
        cap = torch.cuda.get_device_capability(idx)
        info.update({
            "gpu_name": torch.cuda.get_device_name(idx),
            "compute_capability": f"{cap[0]}.{cap[1]}",
            "arch_list": torch.cuda.get_arch_list(),
            "cudnn": torch.backends.cudnn.version(),
            "driver": nvidia_smi(),
        })
    elif device == "mps":
        info["mps_available"] = torch.backends.mps.is_available()
    return info
