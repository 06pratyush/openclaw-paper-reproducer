"""Decide before any download whether this machine can run the experiment."""

from __future__ import annotations

from dataclasses import dataclass, field

from .gpu import Gpu
from .profiles import RESERVE_MIB

MAX_DOWNLOAD_MB = 1024
KEEP_FREE_MB = 5000  # For the packages, and so that a run never fills the disk


@dataclass
class Decision:
    status: str  # "run", "ask" or "not_attempted"
    device: str = "cpu"
    reasons: list[str] = field(default_factory=list)


def decide(needs: dict, card: Gpu | None, disk_free_mb: int, step_mode: bool, ram_mb: int | None = None) -> Decision:
    stop, ask = [], []
    if needs.get("gated"):
        stop.append("needs a login, token or gated model")
    if needs.get("gpus", 1) > 1:
        stop.append(f"needs {needs['gpus']} GPUs")

    vram, device = needs.get("vram_mib", 0), "cpu"
    if vram:
        room = card.total_mib - RESERVE_MIB if card else 0
        if card and vram <= room:
            device = "cuda"
        elif needs.get("cpu_path"):
            ask.append(f"needs {vram} MiB of GPU memory, so it would run on the CPU")
        elif card:
            stop.append(f"needs about {vram} MiB of GPU memory; {card.name} has {room} MiB usable")
        else:
            stop.append("needs a GPU, and none was found")

    if ram_mb is not None and needs.get("ram_mb", 0) > ram_mb:
        stop.append(f"needs {needs['ram_mb']} MB of system memory; this machine has {ram_mb} MB")

    download = needs.get("download_mb", 0)
    if download * 2 + KEEP_FREE_MB > disk_free_mb:
        stop.append(f"needs {download * 2 + KEEP_FREE_MB} MB of free disk; {disk_free_mb} MB is free")
    elif download > MAX_DOWNLOAD_MB:
        ask.append(f"downloads {download} MB, over the {MAX_DOWNLOAD_MB} MB limit")

    if stop:
        return Decision("not_attempted", device, stop)
    if ask:
        return Decision("ask" if step_mode else "not_attempted", device, ask)
    return Decision("run", device)
