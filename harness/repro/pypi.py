"""Which versions of a package PyPI has ready-made. pip has to build every other one, and old ones often cannot be built any more."""

import json
import platform
import re

from . import claims, envspec


def _order(version: str) -> list[int]:
    return [int(part) for part in re.findall(r"\d+", version)]


def _fits(file: str, python: str) -> bool:
    """Whether pip can install this file as it is. Its name says for which Python and which system it was made."""
    if not file.endswith(".whl"):
        return False
    made_for, abi, system = file.removesuffix(".whl").split("-")[-3:]
    here = int(python.replace(".", ""))
    if system != "any" and not ("manylinux" in system and platform.machine() in system):
        return False
    return any(tag in ("py3", f"cp{here}") or (abi == "abi3" and re.fullmatch(r"cp3\d+", tag) and int(tag[2:]) <= here) for tag in made_for.split("."))


def ready_made(package: str, version: str, python: str, ask=claims.fetch) -> str:
    """What to ask for instead of a version that pip cannot build. Empty if PyPI does not answer, because the case goes on without it."""
    if not re.fullmatch(r"[\w.-]+", package):
        return ""
    try:
        releases = json.loads(ask(f"https://pypi.org/pypi/{package}/json"))["releases"]
        files = {found: [file["filename"] for file in made if not file.get("yanked")] for found, made in releases.items()
                 if re.fullmatch(r"\d+(\.\d+)*(\.post\d+)?", found)}
    except (OSError, ValueError, KeyError, TypeError):
        return ""
    good = sorted((found for found, names in files.items() if any(_fits(name, python) for name in names)), key=_order)
    others = [other for other in sorted(envspec.PYTHONS, key=_order) if any(_fits(name, other) for name in files.get(version, []))]
    said = [f"No version of {package} is ready-made for Python {python}"]
    if good:
        closest = next((found for found in good if _order(found) >= _order(version)), good[-1])
        said = [f"For Python {python}, the closest ready-made version is {package}=={closest}" + (f", and the newest is {good[-1]}" if closest != good[-1] else "")]
    if others:
        said.append(f"{package}=={version} itself is ready-made for Python {', '.join(others)}")
    return ". ".join(said)
