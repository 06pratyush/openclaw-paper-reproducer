"""Can this machine's local model do the agents' jobs? Runs the real agents on real repos.

    python3 bench/run.py [task ...] [--repeat 3]

Scout tasks start from the link to a paper's code. Reader tasks start from a clean case. Fixer tasks start from a failure
seen in an earlier run, saved in bench/errors/. Only the agent's submission is checked, and no paper is run. The one check
that has to execute an agent's edit does that in an empty container without a network.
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
from repro import container, envspec, gpu, guard, profiles, report, runs, setup, tools  # noqa: E402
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


def build_fixed(case: Case) -> bool:
    """PyPI has no version of PyYAML before 6 ready-made for a newer Python, and none of them can be built any more."""
    return not re.search(r"(==|~=|<=?) ?[0-5]\b|<6", packages(case).get("pyyaml", "")) or case.environment()["python"] in ("3.8", "3.9")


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
exec(compile(ast.Module([load], []), "trainer.py", "exec"), {"args": args, "model": model, "os": mock.Mock(), "torch": torch, "best_prec1": 0})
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


def call_fixed(case: Case) -> bool:
    """The third argument of Planetoid used to be `transform`. The name makes the old call right again, and so does the version that the README gives."""
    edit = case.pending_edit()
    if edit:
        return edit["path"] == "train.py" and re.search(r"\( ?path, name,.* transform ?= ?T\.NormalizeFeatures\(\),? ?\)", " ".join(edit["new"].split())) is not None
    return packages(case).get("torch-geometric") == "torch-geometric==1.5.0"


def claims_one_of(*known):
    """Whether the scout's choice is a result that the authors report for that very command."""
    return lambda case: bool(got := case.proposal()) and any(
        got["value"] in values and re.search(command, got["command"]) and re.search(label, got["metric"]["label"], re.I)
        for values, command, label in known)


CONFLICT = {"python": "3.11", "pip": ["numpy", "scipy", "networkx==1.11", "scikit-learn", "hyperopt==0.1.1", "torch"]}
BUILD = {"python": "3.11", "pip": ["numpy", "scipy", "networkx", "scikit-learn", "pyyaml==5.4.1", "tqdm", "torch"]}
SGC = {"python": "3.12", "pip": ["torch==2.8.0", "numpy", "scipy", "networkx==1.11", "scikit-learn", "hyperopt==0.1.1"]}
WHISPER = {"python": "3.11", "pip": ["more-itertools", "numba", "numpy", "tiktoken", "torch", "tqdm", "triton>=2.0.0", "jiwer",
                                     "pandas", "regex", "torchaudio", "ipywidgets"]}
RESNET = {"python": "3.11", "pip": ["torch", "torchvision", "numpy"]}
GRACE = {"python": "3.11", "pip": ["torch", "torch-geometric", "scikit-learn", "numpy", "pyyaml"]}

# name: demo, agent, starting environment, saved failure and what the harness called it, check
TASKS = {
    "find-sgc": ("https://github.com/Tiiiger/SGC", "scout", None, None, "", claims_one_of(
        (["81.0"], "citation.py.*cora", "test acc"), (["71.9"], "citation.py.*citeseer", "test acc"), (["78.9"], "citation.py.*pubmed", "test acc"),
        (["94.9"], "reddit.py", "test"))),
    "find-gat": ("https://github.com/Diego999/pyGAT", "scout", None, None, "", claims_one_of((["84.2", "85.3", "83.0"], "train.py", "accuracy=$"))),
    "find-vgae": ("https://github.com/zfjsail/gae-pytorch", "scout", None, None, "", claims_one_of(
        (["91.4"], "gae/train.py", "roc"), (["92.6"], "gae/train.py", "ap"))),
    "find-hgcn": ("https://github.com/HazyResearch/hgcn", "scout", None, None, "", claims_one_of(
        (["93.79"], "lp.*cora.*HGCN", "test_roc"), (["95.17"], "lp.*pubmed.*HGCN", "test_roc"), (["87.14"], "lp.*disease_lp.*HGCN", "test_roc"),
        (["97.43"], "lp.*airport.*HGCN", "test_roc"), (["76.77"], "nc.*disease_nc.*HGCN", "test_(acc|f1)"))),
    "find-wrn": ("https://github.com/meliketoy/wide-resnet.pytorch", "scout", None, None, "", claims_one_of(
        (["96.21"], "main.py.*28.*10.*cifar10(?!0)", "acc@1"), (["96.55"], "main.py.*28.*20.*cifar10(?!0)", "acc@1"), (["96.27"], "main.py.*28.*10.*0.3.*cifar10(?!0)", "acc@1"),
        (["81.02", "81.49"], "main.py.*28.*10.*cifar100", "acc@1"))),
    "find-graphmae": ("https://github.com/THUDM/GraphMAE", "scout", None, None, "", claims_one_of(
        (["84.2"], r"transductive.*cora.*--use_cfg|run_transductive\.sh cora", "acc"), (["73.4"], r"transductive.*citeseer.*--use_cfg|run_transductive\.sh citeseer", "acc"),
        (["81.1"], r"transductive.*pubmed.*--use_cfg|run_transductive\.sh pubmed", "acc"), (["74.50"], r"inductive.*ppi.*--use_cfg|run_inductive\.sh ppi", "f1|acc"))),
    "find-dualcl": ("https://github.com/hiyouga/Dual-Contrastive-Learning", "scout", None, None, "", claims_one_of(
        (["92.40"], "main.py(?!.*roberta)(?!.*(trec|subj|pc|cr))", "best acc"), (["94.91"], "main.py.*roberta(?!.*(trec|subj|pc|cr))", "best acc"))),
    "read-sgc": ("sgc", "reader", None, None, "", lists("torch", "numpy", "scipy", "networkx", "scikit-learn")),
    "read-resnet20": ("resnet20", "reader", None, None, "", lists("torch", "torchvision")),
    "read-pygcn": ("pygcn", "reader", None, None, "", lists("torch", "numpy", "scipy")),
    "read-whisper": ("whisper", "reader", None, None, "", lists("torch", "torchaudio", "tiktoken", "numba", "jiwer", "pandas")),
    "fix-conflict": ("sgc", "fixer", CONFLICT, "conflict.txt", runs.INSTALL_FAILED, conflict_fixed),
    "fix-build": ("sgc", "fixer", BUILD, "build.txt", runs.INSTALL_FAILED, build_fixed),
    "fix-networkx": ("sgc", "fixer", SGC, "networkx.txt", "", networkx_fixed),
    "fix-torchaudio": ("whisper", "fixer", WHISPER, "torchaudio.txt", "", torchaudio_fixed),
    "fix-epoch": ("resnet20", "fixer", RESNET, "epoch.txt", "", epoch_edit),
    "fix-call": ("https://github.com/CRIPAC-DIG/GRACE", "fixer", GRACE, "call.txt", "", call_fixed),
}
# What a person has confirmed before an agent repairs a paper that has no file in demos/.
CLAIMS = {"https://github.com/CRIPAC-DIG/GRACE": {"command": "python train.py --dataset Cora", "value": "83.3", "label": "F1Mi=",
                                                  "quote": "83.3±0.4 | 72.1±0.5 | 86.7±0.1 | 84.2±0.1"}}
MESSAGES = {"scout": "Submit one result of this paper to check.",
            "reader": "Work out the environment for this paper.", "fixer": "The last attempt failed. Submit one fix."}


def run(name: str, number: int) -> dict:
    demo, agent, environment, error, problem, check = TASKS[name]
    if demo.startswith("https://"):
        case, _ = tools.open_draft(demo, "step", "")
    else:
        claim = json.loads((ROOT / "demos" / f"{demo}.json").read_text(encoding="utf-8"))
        case, _ = tools.open_case({**claim, "id": f"{name}-{number}"}, "step")
    case.make_current()
    if demo in CLAIMS:
        if (sent := tools.submit_claim(**CLAIMS[demo]))["status"] == "rejected":
            raise RuntimeError(f"{name} has a broken claim: {sent['problems']}")
        runs.decide(case, case.gate("confirm")["hash"], "allow")
        runs.confirm(case)
    if environment:
        set_up = tools.submit_environment(**environment)
        if set_up["status"] != "accepted":
            raise RuntimeError(f"{name} has a broken starting environment: {set_up['problems']}")
        if demo in CLAIMS:  # The harness looks up in the image what a function takes.
            container.build(envspec.dockerfile(case.environment()), HOME / "build.txt")
        output = (ROOT / "bench" / "errors" / error).read_text(encoding="utf-8")
        case.record_attempt({"number": 1, "status": "error", "problem": problem, "tail": output,
                             "errors": report.error_chain(output), "frames": report.frames(output), "total_seconds": 0, "state": case.state()})
    before, started = case.state(), time.monotonic()
    subprocess.run(["bash", str(ROOT / "openclaw" / "run.sh"), "agent", "--local", "--agent", agent, "--session-id",
                    case.folder.name, "--message", MESSAGES[agent], "--timeout", "300"],
                   stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=360)
    changed, seconds = case.state() != before or case.proposal() is not None, round(time.monotonic() - started)
    if agent == "scout":
        got = case.proposal() or {"metric": {}}
        return {"task": name, "run": number, "passed": bool(check(case)), "seconds": seconds, "label": got["metric"].get("label"),
                **{k: got.get(k) for k in ("command", "value", "source")}}
    return {"task": name, "run": number, "passed": changed and bool(check(case)), "seconds": seconds, "environment": case.environment(), "edit": case.pending_edit()}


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
