"""Build images and run commands in throwaway Docker containers."""

from __future__ import annotations

import hashlib
import os
import shutil
import subprocess
import threading
import uuid
from dataclasses import dataclass
from pathlib import Path

from . import probe

MAX_LOG_BYTES = 20 * 2**20
MIN_DISK_MB = 2000  # Below this, a run or a build is stopped. A full disk can take the whole of WSL down.
DISK_FULL = "stopped because the disk is almost full"


@dataclass(frozen=True)
class Result:
    code: int
    output: str
    problem: str = ""

    @property
    def ok(self) -> bool:
        return self.code == 0 and not self.problem


def image_tag(dockerfile: str) -> str:
    return "paper-reproducer:" + hashlib.sha256(dockerfile.encode()).hexdigest()[:16]


def run_args(name: str, image: str, work: Path, cache: Path, command: str, gpu_uuid: str | None,
             online: bool, memory_mb: int, own_cache: bool = False) -> list[str]:
    """Attempts run online with a writable cache. Verification is offline, with a cache that is read-only or a copy."""
    args = ["docker", "run", "--rm", "--name", name, "--cap-drop", "ALL", "--security-opt", "no-new-privileges",
            "--pids-limit", "1024", "--memory", f"{memory_mb}m", "--shm-size", "1g",
            "--network", "bridge" if online else "none",
            "--mount", f"type=bind,src={work},dst=/work",
            "--mount", f"type=bind,src={cache},dst=/cache" + ("" if online or own_cache else ",readonly"),
            "--tmpfs", "/tmp:size=1g"]
    if hasattr(os, "getuid"):
        args += ["--user", f"{os.getuid()}:{os.getgid()}"]
    if gpu_uuid:
        # By UUID, so a machine with several cards uses the one that pre-flight measured.
        args += ["--gpus", f"device={gpu_uuid}"]
    return [*args, image, "bash", "-c", command]


def execute(args: list[str], timeout_s: float, log: Path, stdin: str | None = None, name: str | None = None) -> Result:
    """Run a command with a time limit and an output limit, keeping the full log on disk."""
    process = subprocess.Popen(args, stdin=subprocess.PIPE if stdin is not None else subprocess.DEVNULL,
                               stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    problem = ""

    def stop(reason: str) -> None:
        nonlocal problem
        problem = problem or reason
        if name:  # Killing the docker client alone would leave the container running.
            subprocess.run(["docker", "rm", "-f", name], capture_output=True)
        process.kill()
        if name:  # The client may have created it only just now.
            process.wait()
            subprocess.run(["docker", "rm", "-f", name], capture_output=True)

    def watch_disk() -> None:
        while not finished.wait(5):
            if probe.disk_free_mb(log.parent) < MIN_DISK_MB:
                return stop(DISK_FULL)

    finished = threading.Event()
    timer = threading.Timer(timeout_s, stop, [f"stopped after {timeout_s:.0f}s"])
    timer.start()
    threading.Thread(target=watch_disk, daemon=True).start()
    size, chunks = 0, []
    try:
        if stdin is not None:
            process.stdin.write(stdin.encode())
            process.stdin.close()
        with log.open("wb", buffering=0) as out:  # Unbuffered, so the log can be followed during a run.
            while chunk := process.stdout.read1(65536):
                size += len(chunk)
                if size > MAX_LOG_BYTES:
                    stop("too much output")
                    break
                out.write(chunk)
                chunks.append(chunk)
        code = process.wait()
    except BaseException:  # Also when the agent's run is cancelled, or the container would keep the GPU.
        stop("interrupted")
        raise
    finally:
        timer.cancel()
        finished.set()
    return Result(code, b"".join(chunks).decode("utf-8", errors="replace"), problem)


def build(dockerfile: str, log: Path, timeout_s: float = 1800) -> tuple[str, Result]:
    """Build from the Dockerfile alone. There is no build context for it to copy from."""
    if not shutil.which("docker"):
        raise RuntimeError("Docker is not installed or not on PATH")
    tag = image_tag(dockerfile)
    if subprocess.run(["docker", "image", "inspect", tag], capture_output=True).returncode == 0:
        return tag, Result(0, "")  # So the final check runs in the very image that passed the attempt.
    # The image never leaves this machine, and Docker's default compression takes most of the build time.
    output = f"type=image,name={tag},compression=zstd,compression-level=1,unpack=true"
    return tag, execute(["docker", "build", "--output", output, "-"], timeout_s, log, stdin=dockerfile)


def packages(tag: str) -> list[str]:
    """What is really installed. The environment may only say `torch`."""
    done = subprocess.run(["docker", "run", "--rm", "--pull", "never", "--network", "none", tag, "pip", "freeze"],
                          capture_output=True, text=True, timeout=60)
    return done.stdout.split("\n")[:-1] if done.returncode == 0 else []


# pip's own reading of rules such as "torch>=2.1,<3".
MET = """
import sys
from importlib.metadata import version
from pip._vendor.packaging.requirements import Requirement
for need in map(Requirement, sys.argv[1:]):
    if need.extras or need.url or not need.specifier.contains(have := version(need.name), prereleases=True):
        sys.exit(1)
    print(need.name, have)
"""


def met(tag: str, rules: list[str]) -> list[str]:
    """The installed version of each package, if all of them fit these rules already. Otherwise nothing."""
    done = subprocess.run(["docker", "run", "--rm", "--pull", "never", "--network", "none", tag, "python", "-c", MET, *rules],
                          capture_output=True, text=True, timeout=60)
    return done.stdout.splitlines() if done.returncode == 0 else []


# The function around the first of these lines that names what it takes. A wrapper with only *args says nothing.
TAKES = """
import ast, sys
for file, line in zip(sys.argv[1::2], map(int, sys.argv[2::2])):
    around = [node for node in ast.walk(ast.parse(open(file, encoding="utf-8").read()))
              if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.lineno <= line <= node.end_lineno]
    if around and {arg.arg for arg in around[-1].args.args + around[-1].args.kwonlyargs} - {"self", "cls"}:
        print(file.split("site-packages/")[-1] + ": " + around[-1].name + "(" + ast.unparse(around[-1].args) + ")")
        break
"""


def takes(tag: str, places: list[tuple[str, int]]) -> str:
    """The arguments of the function that a crash went through first, as the installed package has them."""
    done = subprocess.run(["docker", "run", "--rm", "--pull", "never", "--network", "none", tag, "python", "-c", TAKES, *(str(x) for place in places for x in place)],
                          capture_output=True, text=True, timeout=60)
    return done.stdout.strip()[:800] if done.returncode == 0 else ""


def new_name() -> str:
    return f"repro-{uuid.uuid4().hex[:12]}"
