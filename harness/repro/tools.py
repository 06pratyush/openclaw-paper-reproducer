"""The actions agents can take. Each one works on the current case and returns plain data.

The plugin exposes these under the same names. `gate` and `decide` belong to the plugin's
approval hook; no agent has a tool for them.
"""

from __future__ import annotations

import json
import re
import tempfile
from dataclasses import asdict
from pathlib import Path

from . import gpu, guard, imports, probe, profiles, report, runs, triage
from .case import Case, edit_text
from .ollama import Ollama

DEMOS = Path(__file__).resolve().parents[2] / "demos"
# What the lead does for each step, word for word. A small model follows this far better than a table in its prompt.
_SPAWN = 'Call sessions_spawn with agentId "{}" and task "{}" Then call sessions_yield.'
STEPS = {
    "reader": _SPAWN.format("reader", "Work out the environment for this paper."),
    "fixer": _SPAWN.format("fixer", "The last attempt failed. Submit one fix."),
    "report": _SPAWN.format("reporter", "Write the report."),
    "attempt": "Call repro_attempt.",
    "verify": "The code ran, but no result is confirmed yet, so do not tell the user one. Call repro_verify.",
    "done": "Tell the user the verdict, its `meaning`, the `reason` and what `code` says, in a few plain sentences. Then stop.",
}
# What the other three agents are told. An agent that is done must hear it, or it goes on looking for more to fix.
WORK = {
    "reader": "Submit the environment with repro_submit_environment. Once it is accepted, stop.",
    "fixer": "Submit one fix for the error in last_attempt. Once it is accepted, stop.",
    "report": "Submit the report with repro_submit_report, then stop.",
}
STOP = "Your part is done. Do not call another tool. Reply with one sentence that says what you did."
UNASKED = ("Do not call any tool now. Tell the user: the approval question could not be shown. Open this chat in Telegram, "
           "in the OpenClaw dashboard or with openclaw/run.sh chat, keep it open, and write: continue")
MAX_LINES, MAX_CHARS, MAX_MATCHES, MAX_FILES = 120, 6000, 25, 120


def preflight(claim: dict, mode: str, card: gpu.Gpu | None, ram: int | None) -> triage.Decision:
    return triage.decide(claim["needs"], card, probe.disk_free_mb(Case.home()), mode == "step", ram)


def open_case(claim: dict, mode: str) -> tuple[Case, triage.Decision]:
    decision = preflight(claim, mode, gpu.pick(gpu.detect()), probe.ram_mb())
    case = Case.create(claim, mode)
    case.log("triage", **asdict(decision))
    if decision.status == "not_attempted":
        case.close({"verdict": "not_attempted", "reason": "; ".join(decision.reasons)})
    else:
        runs.fetch(case)
    if decision.device == "cuda" and (warning := profiles.busy(gpu.pick(gpu.detect()), Ollama())):
        case.log("warning", text=warning)
        decision.reasons.append(warning)
    case.warn(decision.reasons)
    return case, decision


def start(demo: str, mode: str) -> dict:
    known = sorted(p.stem for p in DEMOS.glob("*.json"))
    if demo not in known:
        return {"status": "rejected", "problems": [f"unknown paper {demo!r}; choose one of: {', '.join(known)}"]}
    try:
        previous = Case.current()
    except RuntimeError:
        previous = None
    if previous and not previous.result():
        claim = previous.claim()
        if (claim["id"], claim["mode"]) == (demo, mode):
            return brief()  # Asked twice, or picked up again after a crash.
        # Every case ends with a verdict on disk, so none can be dropped quietly.
        previous.close({"verdict": "failed", "reason": f"abandoned: {demo} was started before this case finished"})
    case, decision = open_case(json.loads((DEMOS / f"{demo}.json").read_text(encoding="utf-8")), mode)
    case.make_current()
    return {**brief(), **({"tell_the_user": decision.reasons} if decision.reasons else {})}


def _next(case: Case) -> str:
    """The one step that makes sense now. A small model follows this better than a flow chart."""
    last = case.last_attempt()
    if case.result():
        return "report" if not (case.notes / "report.md").exists() else "done"
    if case.environment() is None:
        return "reader"
    if last is None or last["state"] != case.state():
        return "attempt"
    if last["status"] == "ok":
        return "verify"
    return "attempt" if runs.can_retry(last) else "fixer"


def _result(result: dict) -> dict:
    # Said outright: an agent that only knew of a proposed edit reported it as made.
    changed = f"Edited: {', '.join(p['path'] for p in result['patches'])}." if result["patches"] else "The paper's code was not changed."
    if result.get("refused_edit"):
        changed += f" An edit to {result['refused_edit']['path']} was proposed, but refused and never applied."
    return {"verdict": result["verdict"], "meaning": report.MEANING[result["verdict"]], "reason": result["reason"], "code": changed}


def _about(claim: dict) -> dict:
    # Without the title, a model made one up from the short name.
    return {"paper": claim.get("title", claim["paper"]), "claim": f"{claim['value']} (allowed gap {claim['tolerance']}). {claim.get('source', '')}"}


def brief() -> dict:
    """The lead's view: what to do now. Shown the error itself, a small model starts fixing it instead of delegating."""
    case = Case.current()
    claim, last, step = case.claim(), case.last_attempt(), _next(case)
    found = {"case": case.folder.name, **_about(claim), "attempts": last["number"] if last else 0, "next": step, "do": STEPS[step]}
    if step in ("attempt", "verify") and case.was_unasked():
        found["do"] = UNASKED
    if step == "done":
        found["result"] = _result(case.result())
        found["report"] = str(case.notes / "report.md")
    return found


def _imports(case: Case) -> list[str]:
    with tempfile.TemporaryDirectory() as folder:
        return imports.outside(runs.checkout(case, Path(folder) / "repo"), case.claim()["command"])


def _in_package(name: str) -> str:
    return (f"the installed package {name}, not the paper's code. Its files cannot be read or edited. Change its version or the Python "
            "version, or add a package that it needs, with repro_submit_environment")


def status() -> dict:
    case = Case.current()
    claim, last, result = case.claim(), case.last_attempt(), case.result()
    step = _next(case)
    found = {"do": WORK.get(step, STOP), "case": case.folder.name, **_about(claim), "command": claim["command"],
             "environment": case.environment(),
             "edits": [p["path"] for p in case.patches()]}
    if step == "reader":
        found["imports"] = _imports(case)
    if step in ("fixer", "report"):
        found["history"] = report.steps(case)
    if step == "fixer":  # Only until a fix is in. After that, the old error would look like proof that the fix did not work.
        found["last_attempt"] = {k: last.get(k) for k in ("number", "problem", "errors")}
        crash = (last.get("frames") or [{}])[-1]
        if crash.get("path"):
            found["last_attempt"]["failed_at"] = report.place(crash)
            found["last_attempt"]["also"] = runs.related(case, crash)
        elif crash.get("package"):
            found["last_attempt"]["failed_at"] = _in_package(crash["package"])
        found["last_attempt"]["output_end"] = last["tail"][-2500:]
    if result:
        found["result"] = _result(result)
        found["applied_edits"] = [edit_text(p) for p in result["patches"]]
        if result.get("refused_edit"):
            found["refused_edit"] = edit_text(result["refused_edit"])
    return found


def _done(result: dict) -> dict:
    if result["status"] == "rejected":
        return result
    # Told only that its edit was refused, the fixer tried another one.
    refused = "Auto mode refuses such edits. Nothing was changed, and the case is closed. " if result["status"] == "refused" else ""
    return {**result, "do": refused + STOP}


def read(path: str = ".", start_line: int = 1) -> dict:
    """Part of a file, or the list of files for a folder."""
    with tempfile.TemporaryDirectory() as folder:
        repo = runs.checkout(Case.current(), Path(folder) / "repo")
        target = guard.resolve(repo, path)
        if target.is_dir():
            files = sorted(p.relative_to(repo).as_posix() for p in target.rglob("*") if p.is_file())
            example = next((f for f in files if Path(f).name.lower().startswith("readme")), files[0] if files else "README.md")
            # Without this, a small model asked for the same list 20 times in a row.
            return {"do": f'To see what is in a file, call repro_read with its path, such as {{"path": "{example}"}}',
                    "files": files[:MAX_FILES], "not_shown": max(0, len(files) - MAX_FILES)}
        if not target.is_file():
            raise ValueError(f"no such file: {path}")
        lines = target.read_text(encoding="utf-8", errors="replace").splitlines()
    first = max(1, start_line)
    text = "\n".join(lines[first - 1:first - 1 + MAX_LINES])[:MAX_CHARS]
    shown = first + text.count("\n")
    return {"path": path, "lines": f"{first}-{shown} of {len(lines)}", "text": text}


def search(text: str) -> dict:
    """Lines that contain the text, with their file and line number."""
    if not text.strip():
        raise ValueError("search text is empty")
    matches = []
    with tempfile.TemporaryDirectory() as folder:
        repo = runs.checkout(Case.current(), Path(folder) / "repo")
        for file in sorted(p for p in repo.rglob("*") if p.is_file() and p.stat().st_size < 2**20):
            content = file.read_bytes()
            if b"\0" in content:
                continue
            for number, line in enumerate(content.decode("utf-8", errors="replace").splitlines(), 1):
                if text.lower() in line.lower():
                    matches.append(f"{file.relative_to(repo).as_posix()}:{number}: {line.strip()[:160]}")
    return {"matches": matches[:MAX_MATCHES], "not_shown": max(0, len(matches) - MAX_MATCHES)}


def submit_environment(**changes) -> dict:
    card = gpu.pick(gpu.detect())
    # The right PyTorch build depends on this machine's driver, which no README can know.
    index = gpu.torch_index(gpu.cuda_version(), card.compute_cap) if card else "cpu"
    case = Case.current()
    listed = {report.name(p).split("-headless")[0] for p in changes.get("pip", []) if isinstance(p, str)}
    missing = [p for p in _imports(case) if p.lower().split("-headless")[0] not in listed] if "pip" in changes else []
    # Said once only: a module can come from a package with an unrelated name, which only the agent can know.
    if case.first_time("missing imports", missing):
        return {"status": "rejected", "problems": [f"the code also imports {', '.join(missing)}. Add these to pip and submit again"]}
    return _done(runs.propose_environment(case, {**changes, "torch_index": index}))


def submit_edit(path: str, old: str, new: str) -> dict:
    return _done(runs.propose_edit(Case.current(), path, old, new))


def attempt() -> dict:
    done = runs.attempt(Case.current())
    return {"status": done["status"], "problem": done["problem"], **brief()}


def verify() -> dict:
    return {"verdict": runs.verify(Case.current())["verdict"], **brief()}


def submit_report(text: str) -> dict:
    return _done(report.write(Case.current(), text))


def gate(action: str) -> dict | None:
    case = Case.current()
    try:
        runs.check_ready(case, action)
    except RuntimeError:
        return None  # The call itself will refuse and explain why.
    found = case.gate(action)
    return None if found is None or case.is_approved(found["hash"]) else found


def decide(hash: str, decision: str) -> dict:
    return runs.decide(Case.current(), hash, decision)


TOOLS = {f.__name__: f for f in (start, brief, status, read, search, submit_environment, submit_edit, attempt, verify,
                                 submit_report, gate, decide)}


def call(name: str, params: dict):
    """Run a tool. Problems the agent can act on come back as data, not as a crash."""
    try:
        return TOOLS[name](**params)
    except (RuntimeError, ValueError, OSError, TypeError) as err:
        return {"status": "error", "problems": [re.sub(r"\s+", " ", str(err))[:600]]}
