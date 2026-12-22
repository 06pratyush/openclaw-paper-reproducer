"""Write the OpenClaw config for this machine: the model that fits its GPU, and local paths."""

from __future__ import annotations

import json
import os
import secrets
from pathlib import Path

from .case import Case
from .profiles import Choice

ROOT = Path(__file__).resolve().parents[2]


def config(choice: Choice, ollama_url: str, token: str) -> dict:
    made = json.loads((ROOT / "openclaw" / "config.json").read_text(encoding="utf-8"))
    made["gateway"]["auth"] = {"mode": "token", "token": token}
    provider = made["models"]["providers"]["ollama"]
    provider["baseUrl"] = ollama_url
    provider["models"] = [{
        "id": choice.model, "name": choice.model, "reasoning": True, "input": ["text"],
        "cost": {"input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0},
        "contextWindow": choice.num_ctx, "contextTokens": choice.num_ctx, "maxTokens": 4096,
        "params": {"num_ctx": choice.num_ctx, "keep_alive": "30m", "temperature": 0.2},
    }]
    made["plugins"]["load"] = {"paths": [str(ROOT / "plugin")]}
    made["plugins"]["entries"]["paper-reproducer"]["config"] = {"root": str(ROOT)}
    agents = made["agents"]
    agents["defaults"]["model"] = {"primary": f"ollama/{choice.model}", "fallbacks": []}
    for name, agent in agents["entries"].items():
        agent["workspace"] = str(ROOT / "openclaw" / "agents" / name)
    return made


def write(choice: Choice, ollama_url: str) -> Path:
    """Kept apart from the user's own ~/.openclaw, so neither can break the other."""
    folder = Case.home() / "openclaw"
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / "openclaw.json"
    token = secrets.token_hex(24)
    if target.exists():
        token = json.loads(target.read_text(encoding="utf-8")).get("gateway", {}).get("auth", {}).get("token", token)
    with os.fdopen(os.open(target, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600), "w", encoding="utf-8") as out:
        json.dump(config(choice, ollama_url, token), out, indent=2)
    return target
