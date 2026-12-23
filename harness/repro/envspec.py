"""Turn structured environment fields into a Dockerfile.

Agents never write Dockerfile lines, so an environment fix cannot run commands, fetch URLs or
touch the evaluation code.
"""

from __future__ import annotations

import json
import re

PYTHONS = {"3.8", "3.9", "3.10", "3.11", "3.12", "3.13"}
INDEXES = {"cpu", "cu118", "cu126", "cu128"}
# These PyTorch builds were never made for Python 3.8, and pip's error for that ("from versions: none") does not say so.
NOT_FOR_38 = {"cu126", "cu128"}
# Their images come with pip 23.0.1, which turns down valid packages on PyTorch's index (it reads "typing_extensions" and
# "typing-extensions" as two names) and then fails to build them. No choice of packages can get around that.
OLD_PIP = {"3.8", "3.9", "3.10"}
# A paper's code may also read variables of its own, which mostly say where its data is. These get a folder of the repo and nothing else.
NOT_THE_PAPERS = re.compile(r"(LD_|PYTHON|PERL|BASH|CUDA|NVIDIA|TORCH|HF_|GIT|PIP_).*|.*_PROXY|TE?MP(DIR)?|PATH|HOME|USER|LOGNAME|ENV|IFS|SHELL")
IN_REPO = re.compile(r"/work(/(?!\.\.?(/|$))[\w.-]+)*/?")
# The first PyTorch 2 that each index has. torchvision's numbers run along with it: 0.22 belongs to 2.7.
FIRST_TORCH = {"cu118": 0, "cu126": 6, "cu128": 7}
# What code from the time of an old PyTorch still needs. Later versions dropped names that it uses.
STILL_OLD = {"numpy": "numpy<1.24", "networkx": "networkx<3"}
# Code for graphs often needs these. PyPI has only their source, and PyG's own page has them ready-made for each PyTorch.
GRAPH_PACKAGES = re.compile(r"(torch[-_](scatter|sparse|cluster|spline[-_]conv)|pyg[-_]lib)(?![A-Za-z0-9._-])", re.I)
FIELDS = {"python", "pip", "apt", "env", "torch_index"}
_VERSION = r"(==|>=|<=|~=|<|>|!=)[A-Za-z0-9.*+!]+"
PIP = re.compile(rf"[A-Za-z0-9][A-Za-z0-9._-]*(\[[A-Za-z0-9,._-]+\])?({_VERSION}(,{_VERSION})*)?")
APT = re.compile(r"[a-z0-9][a-z0-9+.-]+")
# Settings that change how libraries behave, never where Python finds code.
ENV = {
    "OMP_NUM_THREADS": r"\d{1,3}",
    "MKL_NUM_THREADS": r"\d{1,3}",
    "TOKENIZERS_PARALLELISM": r"true|false",
    "PYTORCH_CUDA_ALLOC_CONF": r"[a-z_]+:[A-Za-z0-9.]+(,[a-z_]+:[A-Za-z0-9.]+)*",
    "TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD": r"[01]",
    "SETUPTOOLS_USE_DISTUTILS": r"stdlib|local",
    "PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION": r"python|cpp|upb",
}


def _no_such_torch(spec: dict) -> list[str]:
    """Versions of PyTorch's packages that do not exist for this GPU. Most old papers pin one, and pip would take a whole attempt to say so."""
    first, found = FIRST_TORCH.get(spec.get("torch_index", "cpu")), []
    if first is None:
        return []
    for package in spec["pip"]:
        named = re.match(r"torch(vision|audio)?(?=[=<>~!])", package)
        for sign, major, minor in re.findall(r"(==|<=|~=|<|>=|>)(\d+)(?:\.(\d+))?", package) if named else []:
            version, lowest = (int(major), int(minor or 0)), (0, 15 + first) if named[1] == "vision" else (2, first)
            if sign == "<" and version <= lowest or sign in ("==", "<=", "~=") and version < lowest or named[1] == "vision" and version[0] > 0:
                found.append(package)
    if not found:
        return []
    names = [re.split(r"[=<>~!]", package)[0] for package in spec["pip"]]
    instead = [STILL_OLD.get(name.lower(), name) for name in names]
    return [f"{', '.join(dict.fromkeys(found))} does not exist for this computer's GPU, which needs PyTorch 2.{first} or newer. Old versions of the other "
            f'packages do not install next to that. Submit this instead: {{"python": "3.11", "pip": {json.dumps(instead)}}}']


def is_own(name: str, value: str) -> bool:
    return re.fullmatch(r"[A-Z][A-Z0-9_]{1,40}", name) is not None and not NOT_THE_PAPERS.fullmatch(name) and IN_REPO.fullmatch(value) is not None


def validate(spec: dict) -> list[str]:
    problems = [f"unknown field: {k}" for k in sorted(spec.keys() - FIELDS)]
    if spec.get("python") not in PYTHONS:
        problems.append(f"python must be one of {', '.join(sorted(PYTHONS, key=lambda v: int(v[2:])))}")
    if spec.get("torch_index", "cpu") not in INDEXES:
        problems.append(f"torch_index must be one of {', '.join(sorted(INDEXES))}")
    for name, pattern in (("pip", PIP), ("apt", APT)):
        values = spec.get(name, [])
        if not isinstance(values, list):
            problems.append(f"{name} must be a list")
            continue
        problems += [f"{name} entry not allowed: {v!r}" for v in values if not (isinstance(v, str) and pattern.fullmatch(v))]
    if spec.get("python") == "3.8" and spec.get("torch_index") in NOT_FOR_38 and any(re.match("torch", str(p)) for p in spec.get("pip") or []):
        problems.append("PyTorch for this computer's GPU needs Python 3.9 or newer, so submit another python version")
    if not problems and spec.get("pip"):
        problems += _no_such_torch(spec)
    env = spec.get("env", {})
    if not isinstance(env, dict):
        return problems + ["env must be an object"]
    return problems + [f"env entry not allowed: {k}={v!r}. Allowed: {', '.join(ENV)}. A variable that the paper's own code reads can be set to a "
                       "folder of the repo, such as /work/data" for k, v in env.items()
                       if not is_own(k, str(v)) and (k not in ENV or not re.fullmatch(ENV[k], str(v)))]


def _quoted(packages: list[str]) -> str:
    return " ".join(f'"{p}"' for p in packages)


def dockerfile(spec: dict) -> str:
    problems = validate(spec)
    if problems:
        raise ValueError("; ".join(problems))
    lines = [f"FROM python:{spec['python']}-slim"]
    if spec["python"] in OLD_PIP and spec.get("pip"):
        lines.append("RUN pip install --no-cache-dir --upgrade pip")
    index = f"https://download.pytorch.org/whl/{spec.get('torch_index', 'cpu')}"
    torch = [p for p in spec.get("pip", []) if re.match(r"torch(vision|audio)?(?![A-Za-z0-9._-])", p)]
    codec = [p for p in spec.get("pip", []) if re.match(r"torchcodec(?![A-Za-z0-9._-])", p)]
    # Later installs hold PyTorch at the version already there. Otherwise pip settles a clash with another
    # package by downloading older PyTorch builds until one fits, and nobody is told.
    hold = "pip freeze | grep ^torch > /tmp/torch.txt && "
    held = "-c /tmp/torch.txt "
    if torch:
        # First and in its own layer, so changing another package does not download gigabytes again. Only
        # the PyTorch index is used here, or an unpinned torch could come with the wrong CUDA build.
        main = [p for p in torch if re.match(r"torch(?!vision|audio)", p)]
        extra = [p for p in torch if p not in main]
        if not main or any(re.search("[=<>~!]", p) for p in extra):
            main, extra = torch, []  # A pinned extra decides which PyTorch fits, so pip has to see both.
        lines.append(f"RUN pip install --no-cache-dir --index-url {index} {_quoted(main)}")
        if extra:
            lines.append(f"RUN {hold}pip install --no-cache-dir {held}--index-url {index} {_quoted(extra)}")
        if codec:
            # Its CUDA builds need NVIDIA libraries that PyTorch does not bring along. Reading files works without them.
            lines.append(f"RUN {hold}pip install --no-cache-dir {held}--index-url https://download.pytorch.org/whl/cpu {_quoted(codec)}")
    if spec.get("apt"):
        lines.append("RUN apt-get update && apt-get install -y --no-install-recommends "
                     + " ".join(sorted(spec["apt"])) + " && rm -rf /var/lib/apt/lists/*")
    if spec.get("pip"):
        # All in one layer, so one change installs all of them again. The mount keeps their downloads between
        # builds, outside the image. PyTorch is not kept twice: it is already in its own layer.
        ready = "$(sed -n 's/^torch==/torch-/p' /tmp/torch.txt)"
        page = f"-f https://data.pyg.org/whl/{ready}.html " if torch and any(map(GRAPH_PACKAGES.match, spec["pip"])) else ""
        lines.append(f"RUN --mount=type=cache,id=paper-reproducer-pip,target=/root/.cache/pip {hold if torch else ''}"
                     f"pip install {held if torch else ''}--extra-index-url {index} {page}{_quoted(spec['pip'])}")
    lines += [f'ENV {k}="{v}"' for k, v in sorted(spec.get("env", {}).items())]
    # The repo is mounted at run time and never copied, so no build step can change it.
    # The container's user has no name in the image, and PyTorch among others asks for one.
    lines += ["ENV HOME=/cache USER=repro LOGNAME=repro PYTHONDONTWRITEBYTECODE=1", "WORKDIR /work"]
    return "\n".join(lines) + "\n"
