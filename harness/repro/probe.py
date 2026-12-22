"""Describe this machine: what the agents and the experiments have to work with."""

from __future__ import annotations

import os
import platform
import shutil
import subprocess

from . import gpu, profiles
from .case import Case
from .ollama import Ollama, OllamaError


def ram_mb() -> int | None:
    try:
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") // 2**20
    except (AttributeError, ValueError, OSError):
        return None


def _docker() -> dict:
    if not shutil.which("docker"):
        return {"installed": False, "gpu": False}
    try:
        done = subprocess.run(["docker", "info", "--format", "{{json .Runtimes}}"], capture_output=True, text=True, timeout=20)
    except subprocess.TimeoutExpired:
        return {"installed": True, "running": False, "gpu": False}
    return {"installed": True, "running": done.returncode == 0, "gpu": "nvidia" in done.stdout}


def hardware() -> dict:
    cards = gpu.detect()
    card, cuda = gpu.pick(cards), gpu.cuda_version()
    home = Case.home()
    disk = shutil.disk_usage(home if home.exists() else home.parent).free // 2**20
    client = Ollama()
    try:
        ollama = {"url": client.url, "running": True, "installed": client.installed(),
                  "loaded": [{"name": m["name"], "vram_mib": m["size_vram"] // 2**20} for m in client.loaded()]}
    except OllamaError:
        ollama = {"url": client.url, "running": False, "installed": [], "loaded": []}
    return {
        "system": platform.platform(), "cpus": os.cpu_count(), "ram_mb": ram_mb(), "disk_free_mb": disk,
        "gpus": [c.as_dict() for c in cards], "selected_gpu": card and card.uuid, "driver_cuda": cuda,
        "torch_index": gpu.torch_index(cuda, card.compute_cap) if card else "cpu",
        "agent_models": [{"model": c.model, "num_ctx": c.num_ctx} for c in profiles.candidates(card.total_mib)] if card else [],
        "docker": _docker(), "ollama": ollama, "warning": profiles.busy(card, client) or None,
    }
