"""Find which outside packages a command needs, by reading the code it runs. Nothing is executed."""

from __future__ import annotations

import ast
import re
import sys
import warnings
from pathlib import Path, PurePosixPath


# Where the pip name is not simply the module's name.
PIP_NAMES = {"sklearn": "scikit-learn", "skimage": "scikit-image", "cv2": "opencv-python-headless", "PIL": "pillow", "yaml": "pyyaml",
             "attr": "attrs", "dateutil": "python-dateutil", "umap": "umap-learn"}


def _always_run(tree: ast.Module) -> list[ast.stmt]:
    """Statements at the top of a module. Imports in a function or a `try` are often optional."""
    inside = [s for top in tree.body if isinstance(top, ast.If) and "__name__" in ast.dump(top.test) for s in top.body]
    return tree.body + inside


def _own_files(files: dict[str, Path], importer: str, level: int, module: str) -> list[str]:
    """The repo's own files that an import loads, or nothing if it comes from outside."""
    folders = list(PurePosixPath(importer).parents)
    # A relative import starts at one known folder. Any other can start wherever the command put the path.
    starts = folders[level - 1:level] if level else folders
    parts = module.split(".") if module else []
    for start in starts:
        found = []
        for depth in range(1 if parts else 0, len(parts) + 1):
            base = start.joinpath(*parts[:depth])
            found += [str(p) for p in (base.with_suffix(".py") if parts[:depth] else base, base / "__init__.py") if str(p) in files]
        if found:
            return found
    return []


def scripts(repo: Path, command: str) -> list[Path]:
    """The repo's shell scripts that a command names."""
    start = re.match(r"\s*cd\s+([\w./-]+)\s*(?:&&|;)", command)
    names = [f"{start[1]}/{name}" if start else name for name in re.findall(r"[\w./-]+\.sh\b", command)]
    return [repo / name for name in names if not name.startswith("/") and ".." not in name and (repo / name).is_file()]


def _started(files: dict[str, Path], command: str) -> list[str]:
    """The Python files that a command names, either as files or as modules after -m."""
    names = [name.removeprefix("./") for name in re.findall(r"[\w./-]+\.py\b", command)]
    for module in re.findall(r"python[\d.]*\s(?:[^;&|]*?\s)?-m\s+([\w.]+)", command):
        path = module.replace(".", "/")
        names += [f"{path}.py", f"{path}/__main__.py"]
    return [min((f for f in files if f == name or f.endswith(f"/{name}")), key=len, default="") for name in names]


def reach(repo: Path, command: str) -> tuple[list[str], set[str]]:
    """The repo's Python files that a command runs or loads, and the outside modules they need."""
    files = {p.relative_to(repo).as_posix(): p for p in repo.rglob("*.py")}
    command = "\n".join([command, *(file.read_text(encoding="utf-8", errors="replace") for file in scripts(repo, command))])
    todo = _started(files, command)
    seen, found = {""}, set()
    while todo:
        file = todo.pop()
        if file in seen:
            continue
        seen.add(file)
        try:
            with warnings.catch_warnings(action="ignore"):
                tree = ast.parse(files[file].read_text(encoding="utf-8", errors="replace"))
        except (SyntaxError, ValueError):
            continue  # Python 2 code, for example.
        for node in _always_run(tree):
            if isinstance(node, ast.Import):
                wanted = [(0, a.name) for a in node.names]
            elif isinstance(node, ast.ImportFrom):
                stem = node.module or ""
                wanted = [(node.level, f"{stem}.{a.name}".strip(".")) for a in node.names]
            else:
                continue
            for level, module in wanted:
                own = _own_files(files, file, level, module)
                todo += own
                if not own and not level and module.split(".")[0] not in sys.stdlib_module_names:
                    found.add(module.split(".")[0])
    return sorted(seen - {""}), found


def variables(repo: Path) -> set[str]:
    """The environment variables that the repo's code reads."""
    code = "\n".join(p.read_text(encoding="utf-8", errors="replace") for p in repo.rglob("*") if p.suffix in (".py", ".sh", ".ipynb") and p.is_file())
    return {a or b for a, b in re.findall(r"environ(?:\.get\(|\[)\s*\\?['\"](\w+)|getenv\(\s*\\?['\"](\w+)", code)}


def outside(repo: Path, command: str) -> list[str]:
    """The pip names of the packages that the command cannot start without."""
    found = reach(repo, command)[1]
    return sorted(PIP_NAMES.get(module, module.replace("_", "-")) for module in found)
