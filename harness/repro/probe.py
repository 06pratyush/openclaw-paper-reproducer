"""Describe this machine: what the agents and the experiments have to work with."""

from __future__ import annotations

import os
import platform
import re
import shutil
import subprocess
from pathlib import Path

from . import gpu, profiles
from .case import Case
from .ollama import Ollama, OllamaError


def ram_mb() -> int | None:
    try:
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") // 2**20
    except (AttributeError, ValueError, OSError):
        return None


def disk_free_mb(home: Path, windows: Path = Path("/mnt/c")) -> int:
    """WSL's own disk claims up to 1 TB, but it is a file on a Windows drive. When that drive is full, WSL crashes."""
    places = [home if home.exists() else home.parent]
    if "microsoft" in platform.release().lower() and windows.exists():
        places.append(windows)
    return min(shutil.disk_usage(p).free for p in places) // 2**20


def _docker() -> dict:
    if not shutil.which("docker"):
        return {"installed": False, "gpu": False}
    try:
        done = subprocess.run(["docker", "info", "--format", "{{json .Runtimes}}"], capture_output=True, text=True, timeout=20)
    except subprocess.TimeoutExpired:
        return {"installed": True, "running": False, "gpu": False}
    return {"installed": True, "running": done.returncode == 0, "gpu": "nvidia" in done.stdout}


def gpu_in_docker(run=subprocess.run) -> str:
    """Start an empty container with the GPU, as every experiment does. Returns what to do if that does not work."""
    if not shutil.which("docker"):
        return "Docker is not installed: https://docs.docker.com/engine/install/"
    try:
        done = run(["docker", "run", "--rm", "--network", "none", "--gpus", "all", "python:3.11-slim", "nvidia-smi", "-L"],
                   capture_output=True, text=True, timeout=600)
    except subprocess.TimeoutExpired:
        return "Docker did not start a container within 10 minutes"
    said = next((line for line in done.stderr.splitlines() if re.search("error|denied|cannot", line, re.I)), done.stderr.strip()[-200:])
    if done.returncode == 0:
        return ""
    if "permission denied" in said.lower():
        return "Docker does not let you in. Run `sudo usermod -aG docker $USER`, then close this terminal and open a new one"
    if "docker daemon" in said.lower() or "docker api" in said.lower():
        return "Docker is not running. Start it with `sudo systemctl start docker`, or open Docker Desktop"
    if re.search("registry|pull|lookup|timeout", said, re.I):
        return f"Docker could not download python:3.11-slim: {said}"
    return ("Docker cannot use the GPU. Install the NVIDIA container toolkit: "
            f"https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html (Docker said: {said})")


def needs(root: Path, client: Ollama | None = None, docker=gpu_in_docker) -> list[tuple[str, str]]:
    """Everything that this project needs from the machine, each with what to do if it is missing."""
    card, client, free = gpu.pick(gpu.detect()), client or Ollama(), disk_free_mb(Case.home()) // 1024
    try:
        client.installed()
        ollama = ""
    except OllamaError:
        ollama = f"Nothing answers at {client.url}. Install Ollama with `curl -fsSL https://ollama.com/install.sh | sh`, or start it with `ollama serve`"
    driver = "No NVIDIA GPU was found. On Windows the driver belongs in Windows, and not in WSL: https://docs.nvidia.com/cuda/wsl-user-guide/"
    on_windows = "microsoft" in platform.release().lower() and str(root).startswith("/mnt/")
    small = f"The local model needs a card with at least 6 GB, and this one has {card.total_mib} MiB" if card and not profiles.candidates(card.total_mib) else ""
    return [
        ("Folder", f"{root} is on a Windows drive, and OpenClaw loads no plugins from there. Clone into your Linux home folder" if on_windows else ""),
        ("Git", "" if shutil.which("git") else "Install it, for example with `sudo apt install git`"),
        (f"GPU: {card.name}" if card else "GPU", small if card else driver),
        ("Docker, with the GPU", docker()),
        ("Ollama", ollama),
        (f"Disk: {free} GB free", "" if free >= 20 else "One paper can need 15 GB, because PyTorch is large. On WSL, your Windows drive counts too"),
    ]


def hardware() -> dict:
    cards = gpu.detect()
    card, cuda = gpu.pick(cards), gpu.cuda_version()
    client = Ollama()
    try:
        ollama = {"url": client.url, "running": True, "installed": client.installed(),
                  "loaded": [{"name": m["name"], "vram_mib": m["size_vram"] // 2**20} for m in client.loaded()]}
    except OllamaError:
        ollama = {"url": client.url, "running": False, "installed": [], "loaded": []}
    return {
        "system": platform.platform(), "cpus": os.cpu_count(), "ram_mb": ram_mb(), "disk_free_mb": disk_free_mb(Case.home()),
        # Without the cards' serial numbers, because people paste this into public issues.
        "gpus": [{k: v for k, v in c.as_dict().items() if k != "uuid"} for c in cards], "selected_gpu": card and card.index, "driver_cuda": cuda,
        "torch_index": gpu.torch_index(cuda, card.compute_cap) if card else "cpu",
        "agent_models": [{"model": c.model, "num_ctx": c.num_ctx} for c in profiles.candidates(card.total_mib)] if card else [],
        "docker": _docker(), "ollama": ollama, "warning": profiles.busy(card, client) or None,
    }
