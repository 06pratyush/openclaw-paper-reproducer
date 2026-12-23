"""Minimal client for the native Ollama API."""

from __future__ import annotations

import json
import os
import re
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor


class OllamaError(RuntimeError):
    pass


def read_ahead(path: str, readers: int = 6) -> int:
    """Bring a file into memory with several reads in flight, which on WSL is several times faster than one."""
    with open(path, "rb") as file:
        size = os.fstat(file.fileno()).st_size
    step = size // readers + 1

    def part(number: int) -> int:
        done, want = 0, min(step, size - number * step)
        with open(path, "rb", buffering=0) as own:
            own.seek(number * step)
            while done < want and (data := own.read(min(want - done, 2**20))):
                done += len(data)
        return done
    with ThreadPoolExecutor(readers) as pool:
        return sum(pool.map(part, range(readers)))


class Ollama:
    def __init__(self, url: str | None = None):
        self.unloaded: list[str] = []
        self.url = (url or os.environ.get("REPRO_OLLAMA_URL") or "http://127.0.0.1:11434").rstrip("/")

    def call(self, path: str, body: dict | None = None, timeout: float = 60) -> dict:  # a cold start is slow
        data = json.dumps(body).encode() if body is not None else None
        request = urllib.request.Request(self.url + path, data=data, headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(request, timeout=timeout) as reply:
                return json.load(reply)
        except urllib.error.HTTPError as err:
            raise OllamaError(f"{path}: HTTP {err.code} {err.read(300).decode(errors='replace')}") from err
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as err:
            raise OllamaError(f"{self.url}{path}: {err}") from err

    def pull(self, model: str, show=print, timeout: float = 300) -> None:
        """Download a model, and say after every tenth how far it is."""
        request = urllib.request.Request(self.url + "/api/pull", data=json.dumps({"model": model}).encode(), headers={"Content-Type": "application/json"})
        step, tenths = {}, set()
        try:
            with urllib.request.urlopen(request, timeout=timeout) as reply:
                for step in map(json.loads, reply):
                    if step.get("error"):
                        raise OllamaError(f"could not download {model}: {step['error']}")
                    total = step.get("total", 0)
                    if total > 10**8 and (tenth := step.get("completed", 0) * 10 // total) not in tenths:  # The other parts are tiny.
                        tenths.add(tenth)
                        show(f"downloading {model}: {tenth * 10}% of {total / 10**9:.1f} GB")
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as err:
            raise OllamaError(f"could not download {model}: {err}") from err
        if step.get("status") != "success":
            raise OllamaError(f"the download of {model} stopped before its end. Run this again, and it goes on from there")

    def installed(self) -> list[str]:
        return [m["name"] for m in self.call("/api/tags").get("models", [])]

    def loaded(self) -> list[dict]:
        return self.call("/api/ps").get("models", [])

    def load(self, model: str, num_ctx: int, timeout: float = 300) -> dict:
        """Load a model at a given context size and return its /api/ps entry."""
        self.call("/api/generate", {"model": model, "stream": False, "keep_alive": "30m",
                                    "options": {"num_ctx": num_ctx}}, timeout)
        entry = next((m for m in self.loaded() if m["name"] == model), None)
        if entry is None:
            raise OllamaError(f"{model} did not stay loaded")
        return entry

    def unload_all(self, timeout: float = 30) -> list[str]:
        names = [m["name"] for m in self.loaded()]
        for name in names:
            self.call("/api/generate", {"model": name, "keep_alive": 0, "stream": False}, timeout)
        deadline = time.monotonic() + timeout
        while self.loaded():
            if time.monotonic() > deadline:
                raise OllamaError("models are still loaded after unloading")
            time.sleep(0.5)
        self.unloaded += names
        return names

    def prepare_return(self) -> None:
        """After an experiment, get the unloaded models ready so the agents' next request is quick.

        Only a help: Ollama on another machine, or files we may not read, change nothing.
        """
        names, self.unloaded = self.unloaded, []
        for name in names:
            try:
                files = re.findall(r"^(?:FROM|ADAPTER) (/.+)$", self.call("/api/show", {"model": name}).get("modelfile", ""), re.M)
                for file in files:
                    read_ahead(file)
            except (OllamaError, OSError):
                pass


def fully_on_gpu(entry: dict) -> bool:
    """Ollama moves layers to system memory without an error when a model does not fit."""
    return entry.get("size", 0) > 0 and entry.get("size_vram", 0) >= entry["size"]
