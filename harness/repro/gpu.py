"""Find NVIDIA GPUs, pick one, and wait until its memory is really free."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import time
from dataclasses import asdict, dataclass

QUERY = "index,uuid,name,memory.total,memory.free,driver_version,compute_cap"

# WSL keeps nvidia-smi outside PATH for some shells and services.
FALLBACK_PATHS = ("/usr/lib/wsl/lib/nvidia-smi", r"C:\Windows\System32\nvidia-smi.exe")


@dataclass(frozen=True)
class Gpu:
    index: int
    uuid: str
    name: str
    total_mib: int
    free_mib: int
    driver: str
    compute_cap: float | None

    def as_dict(self) -> dict:
        return asdict(self)


def find_smi() -> str | None:
    return shutil.which("nvidia-smi") or next((p for p in FALLBACK_PATHS if os.path.exists(p)), None)


def _smi(*args: str) -> str:
    exe = find_smi()
    if not exe:
        return ""
    try:
        done = subprocess.run([exe, *args], capture_output=True, text=True, timeout=20)
    except (OSError, subprocess.TimeoutExpired):
        return ""
    return done.stdout if done.returncode == 0 else ""


def parse_query(text: str) -> list[Gpu]:
    gpus = []
    for line in text.splitlines():
        cells = [c.strip() for c in line.split(",")]
        if len(cells) != 7 or not cells[0].isdigit():
            continue
        # Cards that share system memory report [N/A] here. They have no fixed budget to plan with.
        if not (cells[3].isdigit() and cells[4].isdigit()):
            continue
        cap = float(cells[6]) if re.fullmatch(r"\d+(\.\d+)?", cells[6]) else None
        gpus.append(Gpu(int(cells[0]), cells[1], cells[2], int(cells[3]), int(cells[4]), cells[5], cap))
    return gpus


def detect() -> list[Gpu]:
    return parse_query(_smi(f"--query-gpu={QUERY}", "--format=csv,noheader,nounits"))


def parse_cuda_version(text: str) -> float | None:
    """Newest CUDA the driver supports. Newer drivers print 'CUDA UMD Version'."""
    found = re.search(r"CUDA (?:UMD )?Version:\s*(\d+\.\d+)", text)
    return float(found[1]) if found else None


def cuda_version() -> float | None:
    return parse_cuda_version(_smi())


def pick(gpus: list[Gpu]) -> Gpu | None:
    """The card with the most memory; on a tie, the one with more of it free."""
    return max(gpus, key=lambda g: (g.total_mib, g.free_mib, -g.index), default=None)


def wait_for_free(uuid: str, need_mib: int, timeout_s: float = 60, poll_s: float = 1,
                  read=detect, sleep=time.sleep, clock=time.monotonic) -> Gpu:
    """Unloading a model returns before the driver has released its memory, so poll for it."""
    deadline = clock() + timeout_s
    while True:
        gpu = next((g for g in read() if g.uuid == uuid), None)
        if gpu is None:
            raise RuntimeError(f"GPU {uuid} is no longer visible")
        if gpu.free_mib >= need_mib:
            return gpu
        if clock() >= deadline:
            raise RuntimeError(f"{gpu.name}: {gpu.free_mib} MiB free after {timeout_s:.0f}s, need {need_mib} MiB. "
                               "Close other programs that use the GPU")
        sleep(poll_s)


def torch_index(cuda: float | None, compute_cap: float | None) -> str:
    """PyTorch wheel index that works for this driver and this chip."""
    if cuda is None:
        return "cpu"
    if compute_cap is not None and compute_cap >= 12.0:
        # RTX 50 series: no kernels for it in builds older than CUDA 12.8.
        return "cu128" if cuda >= 12.0 else "cpu"
    if compute_cap is not None and compute_cap < 7.5:
        # Pascal and Volta were dropped from the 12.8 builds.
        return "cu126" if cuda >= 12.0 else "cu118"
    if cuda >= 12.8:
        return "cu128"
    if cuda >= 12.0:
        return "cu126"
    return "cu118" if cuda >= 11.8 else "cpu"
