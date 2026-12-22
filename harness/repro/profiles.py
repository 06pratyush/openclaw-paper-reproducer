"""Choose the agents' model from the GPU's memory, and share the GPU with experiments.

The tiers are only a starting point. `fit` loads the model and steps down until all of it is on
the GPU, so a card with less room than expected still ends up with a model that runs well.
"""

from __future__ import annotations

from dataclasses import dataclass

from . import gpu as gpus
from .ollama import Ollama, OllamaError, fully_on_gpu

# Cards report slightly less than their nominal size: 8188 for 8 GB, 12282 for 12 GB.
# OpenClaw skips local models with a context below 16384 tokens.
MIN_CTX = 16384
# Kept free for the desktop and the CUDA runtime.
RESERVE_MIB = 600


@dataclass(frozen=True)
class Choice:
    min_vram_mib: int
    model: str
    num_ctx: int


# Largest first. Ollama needs about 2 GB of the card on top of the loaded size before it puts a
# whole model on the GPU. Loaded sizes measured with Ollama 0.40.25: 4b takes 3471 MiB at 16K and
# 3914 at 32K; 9b takes 6378 at 16K and 7004 at 32K. The two largest are estimates from their
# download sizes, 18 and 23 GB. OpenClaw caps local models at 32K by default.
LADDER = (
    Choice(31000, "qwen3.6:35b", 32768),
    Choice(23000, "qwen3.6:27b", 32768),
    Choice(11000, "qwen3.5:9b", 32768),
    Choice(9500, "qwen3.5:9b", MIN_CTX),
    Choice(7600, "qwen3.5:4b", 32768),
    Choice(5500, "qwen3.5:4b", MIN_CTX),
)


def candidates(total_mib: int) -> list[Choice]:
    """Every rung this card may try, best first."""
    return [c for c in LADDER if total_mib >= c.min_vram_mib]


def fit(total_mib: int, client: Ollama) -> tuple[Choice, dict]:
    """Load the best installed model that runs entirely on the GPU."""
    options = candidates(total_mib)
    if not options:
        raise OllamaError(f"{total_mib} MiB of GPU memory is too little for the local agents; 6 GB is the minimum")
    installed, tried = set(client.installed()), []
    for choice in options:
        if choice.model not in installed:
            tried.append(f"{choice.model}: not installed")
            continue
        client.unload_all()
        entry = client.load(choice.model, choice.num_ctx)
        if fully_on_gpu(entry):
            return choice, entry
        tried.append(f"{choice.model} at {choice.num_ctx}: {entry['size_vram'] * 100 // entry['size']}% on the GPU")
    client.unload_all()
    raise OllamaError("no model fits on the GPU. Tried " + "; ".join(tried))


def busy(card: gpus.Gpu | None, client: Ollama) -> str:
    """A warning when programs outside this project hold much of the GPU, or nothing.

    Two models sharing a small card load ten times slower and can crash each other.
    """
    if card is None:
        return ""
    try:
        ours = sum(m["size_vram"] // 2**20 + 1024 for m in client.loaded())
    except OllamaError:
        ours = 0
    others = card.total_mib - card.free_mib - ours
    if others < 1500:  # A desktop with a browser open uses up to about this much.
        return ""
    return f"other programs hold about {others} MiB of GPU memory; close them, or runs can be slow or crash"


def make_room(card: gpus.Gpu, need_mib: int, client: Ollama, wait=gpus.wait_for_free) -> tuple[gpus.Gpu, list[str]]:
    """Free the GPU for an experiment and return the card plus the models that were unloaded.

    The agents' model stays loaded only when both fit side by side, going by the driver's free
    memory: a loaded model takes about 1 GB more than the size Ollama reports. Ollama loads it
    again by itself on the agents' next request.
    """
    if need_mib + RESERVE_MIB > card.total_mib:
        raise RuntimeError(f"needs {need_mib} MiB, but {card.name} has {card.total_mib} MiB")
    unloaded = client.unload_all() if card.free_mib < need_mib + RESERVE_MIB else []
    return wait(card.uuid, need_mib), unloaded
