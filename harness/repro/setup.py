"""Write the OpenClaw config for this machine: the model that fits its GPU, and local paths."""

from __future__ import annotations

import json
import os
import secrets
from pathlib import Path

from .case import Case
from .profiles import Choice

ROOT = Path(__file__).resolve().parents[2]


def settings(file: Path) -> dict[str, str]:
    """The filled-in lines of a .env file."""
    lines = file.read_text(encoding="utf-8").splitlines() if file.exists() else []
    pairs = (line.split("=", 1) for line in lines if "=" in line and not line.lstrip().startswith("#"))
    return {name.strip(): value.strip().strip("\"'") for name, value in pairs if value.strip().strip("\"'")}


def telegram(values: dict[str, str]) -> dict:
    """One person, by numeric ID, may write to the bot and approve. The token stays in .env, where run.sh reads it."""
    token, user = values.get("TELEGRAM_BOT_TOKEN"), values.get("TELEGRAM_USER_ID", "")
    if not token and not user:
        return {}
    if not token or not (user.isascii() and user.isdigit()):
        raise ValueError(".env needs both TELEGRAM_BOT_TOKEN and TELEGRAM_USER_ID, and the ID must be a number")
    return {
        "channels": {"telegram": {"enabled": True, "dmPolicy": "allowlist", "allowFrom": [user], "groupPolicy": "disabled",
                                  "execApprovals": {"enabled": True, "approvers": [user], "target": "dm"}}},
        "commands": {"ownerAllowFrom": [f"telegram:{user}"]},
        "bindings": [{"agentId": "lead", "match": {"channel": "telegram", "accountId": "*"}}],
    }


def config(choice: Choice, ollama_url: str, token: str, env: dict[str, str] | None = None) -> dict:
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
    return {**made, **telegram(env or {})}


def write(choice: Choice, ollama_url: str) -> Path:
    """Kept apart from the user's own ~/.openclaw, so neither can break the other."""
    folder = Case.home() / "openclaw"
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / "openclaw.json"
    token = secrets.token_hex(24)
    if target.exists():
        token = json.loads(target.read_text(encoding="utf-8")).get("gateway", {}).get("auth", {}).get("token", token)
    made = config(choice, ollama_url, token, settings(ROOT / ".env"))
    with os.fdopen(os.open(target, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600), "w", encoding="utf-8") as out:
        json.dump(made, out, indent=2)
    return target
