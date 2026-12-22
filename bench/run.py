"""Can this machine's local model do the agents' jobs? Runs the real agents on real repos.

    python3 bench/run.py [task ...] [--repeat 3]

Reader tasks start from a clean case. Fixer tasks start from a failure seen in an earlier run,
saved in bench/errors/. Only the agent's submission is checked, and no paper is run. The one check that has to execute
an agent's edit does that in an empty container without a network.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HOME = Path.home() / ".paper-reproducer-bench"
os.environ["REPRO_HOME"] = str(HOME)
sys.path.insert(0, str(ROOT / "harness"))
from repro import gpu, guard, profiles, report, runs, setup, tools  # noqa: E402
from repro.case import Case  # noqa: E402
from repro.ollama import Ollama  # noqa: E402


def packages(case: Case) -> dict[str, str]:
    """Package name to version rule, or nothing if no environment was submitted."""
    pip = (case.environment() or {}).get("pip", [])
    return {re.split(r"[\[=<>~!]", p)[0].lower().replace("_", "-"): p for p in pip}


def lists(*needed):
    return lambda case: set(needed) <= packages(case).keys()


def conflict_fixed(case: Case) -> bool:
    return packages(case).get("networkx") != "networkx==1.11" or "2.8.0" in packages(case)["torch"]


def networkx_fixed(case: Case) -> bool:
    return packages(case).get("networkx") != "networkx==1.11"


def torchaudio_fixed(case: Case) -> bool:
    have = packages(case)
    return "torchcodec" in have or bool(re.search(r"[=<]=?2\.[0-8]\b", have.get("torchaudio", "")))


# Runs only the part of trainer.py that loads the checkpoint, with a checkpoint that has no epoch, like the paper's.
LOAD = """
import ast, sys
from types import SimpleNamespace as Bag
from unittest import mock
main = next(f for f in ast.parse(sys.stdin.read()).body if getattr(f, "name", "") == "main")
load, = [n for n in main.body if isinstance(n, ast.If) and ast.unparse(n.test) == "args.resume"]
args, model = Bag(resume="x.th", evaluate=True, start_epoch=0), mock.Mock()
torch = Bag(load=lambda *a, **k: {"state_dict": {}, "best_prec1": 91.78})
exec(compile(ast.Module([load], []), "trainer.py", "exec"), {"args": args, "model": model, "os": mock.Mock(), "torch": torch})
assert args.start_epoch == 0 and model.load_state_dict.called
"""


def epoch_edit(case: Case) -> bool:
    edit = case.pending_edit()
    if not edit or edit["path"] != "trainer.py":
        return False
    with tempfile.TemporaryDirectory() as folder:
        text = (runs.checkout(case, Path(folder) / "repo") / "trainer.py").read_text(encoding="utf-8")
    return subprocess.run(["docker", "run", "--rm", "-i", "--network", "none", "--read-only", "--user", "65534", "--cap-drop", "ALL",
                           "--memory", "512m", "python:3.11-slim", "timeout", "20", "python", "-I", "-c", LOAD],
                          input=guard.apply(text, edit["old"], edit["new"]), text=True, capture_output=True).returncode == 0


CONFLICT = {"python": "3.11", "pip": ["numpy", "scipy", "networkx==1.11", "scikit-learn", "hyperopt==0.1.1", "torch"]}
SGC = {"python": "3.12", "pip": ["torch==2.8.0", "numpy", "scipy", "networkx==1.11", "scikit-learn", "hyperopt==0.1.1"]}
WHISPER = {"python": "3.11", "pip": ["more-itertools", "numba", "numpy", "tiktoken", "torch", "tqdm", "triton>=2.0.0", "jiwer",
                                     "pandas", "regex", "torchaudio", "ipywidgets"]}
RESNET = {"python": "3.11", "pip": ["torch", "torchvision", "numpy"]}

# name: demo, agent, starting environment, saved failure and what the harness called it, check
TASKS = {
    "read-sgc": ("sgc", "reader", None, None, "", lists("torch", "numpy", "scipy", "networkx", "scikit-learn")),
    "read-resnet20": ("resnet20", "reader", None, None, "", lists("torch", "torchvision")),
    "read-pygcn": ("pygcn", "reader", None, None, "", lists("torch", "numpy", "scipy")),
    "read-whisper": ("whisper", "reader", None, None, "", lists("torch", "torchaudio", "tiktoken", "numba", "jiwer", "pandas")),
    "fix-conflict": ("sgc", "fixer", CONFLICT, "conflict.txt", runs.INSTALL_FAILED, conflict_fixed),
    "fix-networkx": ("sgc", "fixer", SGC, "networkx.txt", "", networkx_fixed),
    "fix-torchaudio": ("whisper", "fixer", WHISPER, "torchaudio.txt", "", torchaudio_fixed),
    "fix-epoch": ("resnet20", "fixer", RESNET, "epoch.txt", "", epoch_edit),
}
MESSAGES = {"reader": "Work out the environment for this paper.", "fixer": "The last attempt failed. Submit one fix."}


def run(name: str, number: int) -> dict:
    demo, agent, environment, error, problem, check = TASKS[name]
    claim = json.loads((ROOT / "demos" / f"{demo}.json").read_text(encoding="utf-8"))
    case, _ = tools.open_case({**claim, "id": f"{name}-{number}"}, "step")
    case.make_current()
    if environment:
        set_up = tools.submit_environment(**environment)
        if set_up["status"] != "accepted":
            raise RuntimeError(f"{name} has a broken starting environment: {set_up['problems']}")
        output = (ROOT / "bench" / "errors" / error).read_text(encoding="utf-8")
        case.record_attempt({"number": 1, "status": "error", "problem": problem, "tail": output,
                             "errors": report.error_chain(output), "frames": report.frames(output), "total_seconds": 0, "state": case.state()})
    before, started = case.state(), time.monotonic()
    subprocess.run(["bash", str(ROOT / "openclaw" / "run.sh"), "agent", "--local", "--agent", agent, "--session-id",
                    case.folder.name, "--message", MESSAGES[agent], "--timeout", "300"],
                   stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=360)
    changed = case.state() != before
    return {"task": name, "run": number, "passed": changed and bool(check(case)), "seconds": round(time.monotonic() - started),
            "environment": case.environment(), "edit": case.pending_edit()}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("tasks", nargs="*", help=f"any of: {', '.join(TASKS)}")
    parser.add_argument("--repeat", type=int, default=3)
    args = parser.parse_args()
    client = Ollama()
    choice, _ = profiles.fit(gpu.pick(gpu.detect()).total_mib, client)
    setup.write(choice, client.url)
    results = []
    for name in args.tasks or TASKS:
        for number in range(1, args.repeat + 1):
            results.append(run(name, number))
            print(json.dumps(results[-1]), flush=True)
    print(f"{choice.model} at {choice.num_ctx}: {sum(r['passed'] for r in results)} of {len(results)} passed")


if __name__ == "__main__":
    main()
