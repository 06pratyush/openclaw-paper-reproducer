"""Files from the internet: those that a claim lists, and those that an unknown paper's code fetches by itself.

A claim lists large files with their SHA-256. They are fetched once, then copied into each new case.

Cases do not share a cache, because edited code could leave changed data behind. These files can be
kept, since a changed one no longer matches its hash.
"""

from __future__ import annotations

import hashlib
import http.client
import re
import shutil
import urllib.request
from pathlib import Path

from . import guard
from .case import Case


# Much code saves its data inside the repo's folder. Each run starts from a clean copy of that folder, and the final
# check is offline, so the harness has to carry the data over. Anything else a run leaves behind is dropped.
DATA_FOLDER = re.compile(r"\.?(data([-_]?(sets?|dir|root|path))?|downloads?|raw|processed|corpus|corpora|pretrained\w*|weights)", re.I)
PACKED = (".zip", ".tar", ".gz", ".tgz", ".bz2", ".xz", ".7z", ".mat", ".h5", ".hdf5", ".parquet", ".arrow")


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


def keep_data(case: Case, work: Path, new: list[str]) -> list[str]:
    """Move the data a run fetched out of its folder. `new` lists the files that are not part of the repo."""
    store, folders = case.folder / "kept", {name.split("/")[0] for name in new if "/" in name and name.lower().endswith(PACKED)}
    kept = set()
    for name in new:
        *parents, file = name.split("/")
        source, target = work / name, store / name
        is_data = file.lower().endswith(PACKED) or any(DATA_FOLDER.fullmatch(p) for p in parents) or (parents and parents[0] in folders)
        if is_data and source.is_file() and not source.is_symlink() and not target.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            source.replace(target)
            kept.add(name if not parents else f"{parents[0]}/")
    return sorted(kept)


def put_back(case: Case, work: Path) -> None:
    """Copies, so that no run can change what the next one gets."""
    store = case.folder / "kept"
    if store.exists():
        shutil.copytree(store, work, dirs_exist_ok=True)
