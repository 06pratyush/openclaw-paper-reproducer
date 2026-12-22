"""Large files that a claim lists with their SHA-256: fetched once, then copied into each new case.

Cases do not share a cache, because edited code could leave changed data behind. These files can be
kept, since a changed one no longer matches its hash.
"""

from __future__ import annotations

import hashlib
import http.client
import shutil
import urllib.request
from pathlib import Path

from . import guard
from .case import Case


def _hash(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def _fetch(url: str, target: Path) -> None:
    """Continue where an earlier try stopped, if the server allows it."""
    done = target.stat().st_size if target.exists() else 0
    request = urllib.request.Request(url, headers={"Range": f"bytes={done}-"} if done else {})
    with urllib.request.urlopen(request, timeout=60) as reply, target.open("ab" if reply.status == 206 else "wb") as out:
        shutil.copyfileobj(reply, out, 2**20)


def keep(item: dict, fetch=_fetch) -> Path:
    """The kept copy of one listed file, downloaded if needed. Its hash is checked every time."""
    kept = Case.home() / "downloads" / item["sha256"]
    if kept.exists() and _hash(kept) == item["sha256"]:
        return kept
    kept.parent.mkdir(parents=True, exist_ok=True)
    part = kept.with_suffix(".part")  # Two cases never run at once, so they cannot both write it.
    try:
        fetch(item["url"], part)
    except (OSError, http.client.HTTPException) as err:
        if getattr(err, "code", None) == 416:  # The part is already as long as the file, so it cannot be right.
            part.unlink()
        raise ConnectionError(f"{item['url']}: {err}") from err
    if _hash(part) != item["sha256"]:
        part.unlink()
        raise ConnectionError(f"{item['url']} does not match its SHA-256")
    part.replace(kept)
    return kept


def place(case: Case, fetch=_fetch) -> None:
    """Put the listed files where the paper's code looks for them. The case gets a copy, so it cannot change ours."""
    for item in case.claim().get("downloads", []):
        target = guard.resolve(case.folder / "cache", item["path"])
        if not target.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(keep(item, fetch), target)
