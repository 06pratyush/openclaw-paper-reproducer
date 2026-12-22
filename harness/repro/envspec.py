"""Turn structured environment fields into a Dockerfile.

Agents never write Dockerfile lines, so an environment fix cannot run commands, fetch URLs or
touch the evaluation code.
"""

from __future__ import annotations

import re

PYTHONS = {"3.8", "3.9", "3.10", "3.11", "3.12", "3.13"}
INDEXES = {"cpu", "cu118", "cu126", "cu128"}
# These PyTorch builds were never made for Python 3.8, and pip's error for that ("from versions: none") does not say so.
NOT_FOR_38 = {"cu126", "cu128"}
# Their images come with pip 23.0.1, which turns down valid packages on PyTorch's index (it reads "typing_extensions" and
# "typing-extensions" as two names) and then fails to build them. No choice of packages can get around that.
OLD_PIP = {"3.8", "3.9", "3.10"}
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
    env = spec.get("env", {})
    if not isinstance(env, dict):
        return problems + ["env must be an object"]
    return problems + [f"env entry not allowed: {k}={v!r}. Allowed: {', '.join(ENV)}" for k, v in env.items()
                       if k not in ENV or not re.fullmatch(ENV[k], str(v))]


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
        lines.append(f"RUN --mount=type=cache,id=paper-reproducer-pip,target=/root/.cache/pip {hold if torch else ''}"
                     f"pip install {held if torch else ''}--extra-index-url {index} {_quoted(spec['pip'])}")
    lines += [f'ENV {k}="{v}"' for k, v in sorted(spec.get("env", {}).items())]
    # The repo is mounted at run time and never copied, so no build step can change it.
    # The container's user has no name in the image, and PyTorch among others asks for one.
    lines += ["ENV HOME=/cache USER=repro LOGNAME=repro PYTHONDONTWRITEBYTECODE=1", "WORKDIR /work"]
    return "\n".join(lines) + "\n"
