"""The steps of a case: propose an environment or an edit, attempt, verify."""

from __future__ import annotations

import os
import platform
import re
import subprocess
import tempfile
import time
from functools import wraps
from pathlib import Path

from . import container, downloads, envspec, gpu, guard, notebook, profiles, report, verdict
from .case import MAX_TEXT, Case, as_code, edit_text
from .ollama import Ollama, OllamaError

MAX_ATTEMPTS = 6
MAX_REFUSED_EDITS = 3
MAX_RUN_SECONDS = 90 * 60
INSTALL_FAILED = "the packages could not be installed"
NETWORK_FAILED = "a download failed"
NETWORK = re.compile(r"name resolution|Could not resolve|failed to resolve source metadata|i/o timeout|TLS handshake timeout|"
                     r"Read timed out|Connection reset|Connection broken|Network is unreachable", re.I)
# The harness installs packages itself and never reads these, so changing one has no effect.
INSTALL_FILES = re.compile(r"(.*/)?(requirements[^/]*\.txt|environment[^/]*\.ya?ml|Dockerfile|Pipfile|pyproject\.toml|setup\.(py|cfg))")


def _one_at_a_time(step):
    @wraps(step)
    def run(case: Case, *args, **options):
        with case.busy():
            return step(case, *args, **options)
    return run


def _git(folder: Path, *args: str, index: Path | None = None) -> str:
    # Hooks and system settings are off, so a cloned repo cannot run anything on the host.
    done = subprocess.run(["git", "-c", "core.hooksPath=/dev/null", "-c", "core.autocrlf=false", *args],
                          cwd=folder, capture_output=True, text=True, timeout=600,
                          env={**os.environ, "GIT_INDEX_FILE": str(index)} if index else None)
    if done.returncode:
        raise RuntimeError(f"git {' '.join(a for a in args if not a.startswith('--'))[:80]}: {done.stderr.strip()[-400:]}")
    return done.stdout.strip()


def fetch(case: Case) -> Path:
    """The pinned commit, downloaded once and then copied into each case. Git works out every hash again for each copy."""
    claim, mirror = case.claim(), case.folder / "source.git"
    if not mirror.exists():
        kept = case.folder.parent.parent / "repos" / f"{claim['commit']}.git"
        if not kept.exists():
            _mirror(claim["repo"], claim["commit"], kept)
        _mirror(str(kept), claim["commit"], mirror)
    return mirror


def _mirror(source: str, commit: str, target: Path) -> None:
    """Built next to its place and then renamed, so a download that was cut off is never mistaken for a full one."""
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as folder:
        building = Path(folder) / "new.git"
        building.mkdir()
        _git(building, "init", "-q", "--bare")
        _git(building, "fetch", "-q", "--depth", "1", source, commit)
        _git(building, "update-ref", "refs/heads/pinned", commit)
        building.rename(target)


def checkout(case: Case, into: Path) -> Path:
    """A clean copy of the pinned commit with the recorded edits applied."""
    claim, mirror = case.claim(), fetch(case)
    into.mkdir(parents=True)
    # The git data stays in the mirror, so the container only ever sees the files. Agents read several
    # files at once, so each checkout has its own index and leaves the mirror untouched.
    split, index = (f"--git-dir={mirror}", f"--work-tree={into}"), into.with_name(into.name + ".index")
    _git(into, *split, "read-tree", claim["commit"], index=index)
    _git(into, *split, "checkout-index", "--all", "--force", "--index", index=index)
    if (_git(into, *split, "diff-index", claim["commit"], index=index)
            or _git(into, *split, "ls-files", "--others", index=index)):
        raise RuntimeError("the checkout does not match the pinned commit")
    if claim.get("notebook"):
        script, dropped = notebook.to_script(guard.resolve(into, claim["notebook"]).read_text(encoding="utf-8"))
        (into / "repro_notebook.py").write_text(script, encoding="utf-8", newline="\n")
        if not any(event["event"] == "notebook converted" for event in case.events()):
            case.log("notebook converted", dropped=dropped)
    # Datasets the repo saves inside itself go to the cache, so the offline check can find them.
    for name in claim.get("cache_dirs", []):
        (case.folder / "cache" / name).mkdir(parents=True, exist_ok=True)
        guard.resolve(into, name).symlink_to(f"/cache/{name}", target_is_directory=True)
    for patch in case.patches():
        target = guard.resolve(into, patch["path"])
        target.write_text(guard.apply(target.read_text(encoding="utf-8"), patch["old"], patch["new"]),
                          encoding="utf-8", newline="\n")
    return into


@_one_at_a_time
def propose_environment(case: Case, changes: dict) -> dict:
    """Fields left out keep their current value."""
    case.check_open()
    spec = {name: value for name, value in {**(case.environment() or {}), **changes}.items() if value}
    problems = envspec.validate(spec)
    if problems:
        return {"status": "rejected", "problems": problems}
    if case.environment() and case.state(spec) == case.state():
        return {"status": "rejected", "problems": ["this is already the environment; change something"]}
    if failed := case.failure(case.state(spec)):
        return {"status": "rejected", "problems": [f"{failed}. That was with exactly this environment, so solve that error instead"]}
    case.set_environment(spec)
    case.log("environment", spec=spec)
    return {"status": "accepted"}


@_one_at_a_time
def propose_edit(case: Case, path: str, old: str, new: str) -> dict:
    case.check_open()
    claim, last = case.claim(), case.last_attempt()
    if last and last["problem"] == INSTALL_FAILED and last["state"] == case.state():
        return {"status": "rejected", "problems": [f"{INSTALL_FAILED}, so no code of the paper has run yet and an edit cannot help. "
                                                   "Change the package list with repro_submit_environment"]}
    if INSTALL_FILES.fullmatch(path):
        return {"status": "rejected", "problems": [f"{path} is never used. Packages only come from repro_submit_environment"]}
    with tempfile.TemporaryDirectory() as folder:
        repo = checkout(case, Path(folder) / "repo")
        try:
            text = guard.resolve(repo, path).read_text(encoding="utf-8")
            old, new = guard.whole_lines(text, old, new)
        except (ValueError, OSError) as err:
            problem = str(err) if isinstance(err, ValueError) else f"no such file in the repo: {path}"
            case.log("edit not usable", path=path, old=old, new=new, reason=problem)
            return {"status": "rejected", "problems": [problem]}
        if (missed := _misses_the_crash(last, case.state(), path, text, old, new)) and case.first_time("edit elsewhere", [path, old, new]):
            case.log("edit not usable", path=path, old=old, new=new, reason=missed)
            return {"status": "rejected", "problems": [missed, *related(case, _in_repo(last)[-1])],
                    "do": "Correct the edit and call repro_submit_edit again. If you are sure that it is right, send the same one again."}
        decision = guard.judge_edit(repo, path, old, new, claim["value"], set(claim.get("eval_files", [])))
    patch = {"path": path, "old": old, "new": new, "action": decision.action, "category": decision.category}
    patch_hash = case.patch_hash(patch)
    case.log("edit proposed", hash=patch_hash, **patch, reason=decision.reason)
    if decision.action == "refuse":
        return {"status": "rejected", "problems": [decision.reason]}
    if decision.action == "allow":
        case.add_patch(patch)
        return {"status": "accepted", "category": decision.category}
    if claim["mode"] == "auto":
        reason = f"needs an edit that auto mode refuses: {decision.reason}"
        return {"status": "refused", **case.close({"verdict": "failed", "reason": reason}, refused_edit=patch)}
    if patch_hash in _refused_edits(case):
        return {"status": "rejected", "problems": ["a person has already refused exactly this edit. Propose a different one"]}
    if (size := len(as_code(edit_text(patch)))) > MAX_TEXT:
        return {"status": "rejected", "problems": [
            f"a person must approve this edit and see every change. That takes {size} characters, and the most is {MAX_TEXT}. "
            "Change fewer lines: only what the error needs"]}
    case.set_pending(patch)
    return {"status": "waiting", "reason": f"a person decides before the next attempt: {decision.reason}"}


KEY = r"\w+\[\s*['\"](\w+)['\"]\s*\]"


def related(case: Case, crash: dict) -> list[str]:
    """What the rest of the file says about the line that crashed. A small model does not go and look for it.

    A line that reads the same missing key would crash next, and an option's default is the value to use without that key.
    """
    with tempfile.TemporaryDirectory() as folder:
        file = guard.resolve(checkout(case, Path(folder) / "repo"), crash["path"])
        if not file.is_file():  # Something that the run itself wrote.
            return []
        text = file.read_text(encoding="utf-8", errors="replace")
    lines = [(n, line.strip()[:160]) for n, line in enumerate(text.splitlines(), 1) if n != crash["line"]]
    found = []
    if variable := re.match(r"[\w.]*?(\w+)\s*=[^=]", crash["code"]):
        name = variable[1].replace("_", "[_-]")  # --start-epoch on the command line is start_epoch in the code
        found += [f"line {n} gives {variable[1]} the value {got[1]} when nothing else sets it: {line}" for n, line in lines
                  if (got := re.search(rf"--{name}\b.*default\s*=\s*([^,)]+)", line))]
    for key in re.finditer(KEY, crash["code"]):
        found += [f"line {n} reads {key[0]} too, so it would crash next: {line}" for n, line in lines if key[0] in line]
    return found[:6]


def _in_repo(last: dict | None) -> list[dict]:
    return [frame for frame in (last or {}).get("frames", []) if frame["path"]]


def _misses_the_crash(last: dict | None, state: str, path: str, text: str, old: str, new: str) -> str | None:
    """Whether the same error would come back after this edit, as far as one can tell without running it."""
    crash = _in_repo(last)
    if not crash or last["state"] != state:
        return None
    first = text[:text.index(old)].count("\n") + 1
    changed = range(first, first + max(1, len(old.splitlines())))
    if not any(f["path"] == path and f["line"] in changed for f in crash):
        return f"the run stopped at {report.place(crash[-1])}. This edit does not change that line, so the same error would come back."
    if path != crash[-1]["path"] or not any(e.startswith("KeyError") for e in last["errors"]):
        return None
    for key in re.finditer(KEY, crash[-1]["code"]):
        if "setdefault" in new or re.search(re.escape(key[0]) + r"\s*=[^=]", new):
            continue  # The edit adds the key, so later lines can read it.
        for n, line in enumerate(text.splitlines(), 1):
            if n not in changed and n > crash[-1]["line"] and key[0] in line:
                return f"line {n} reads {key[0]} too, so the same error would come back there: {line.strip()[:160]}. Replace all these lines in one edit."
    return None


def check_ready(case: Case, action: str) -> None:
    """Whether `action` makes sense now, apart from approval. A person is only asked about steps that can run."""
    case.check_open()
    last = case.last_attempt()
    if action == "verify":
        if not last or last["status"] != "ok" or last["state"] != case.state():
            raise RuntimeError("the current environment and edits have not had a successful attempt yet")
        return
    if case.environment() is None:
        raise RuntimeError("no environment has been submitted yet")
    if last and last["state"] == case.state() and not can_retry(last):
        raise RuntimeError(f"nothing has changed since attempt {last['number']}")


def _refused_edits(case: Case) -> list[str]:
    return [e["edit"] for e in case.events() if e["event"] == "decision" and e["decision"] == "deny" and e.get("edit")]


def decide(case: Case, gate_hash: str, decision: str) -> dict:
    """Record a person's answer. Only the plugin's approval hook and the terminal call this.

    "cancelled" means the question never reached anyone, or the run was stopped while it was open. The
    step stays unapproved and can be asked again. "timeout" means nobody answered, which ends the case.
    """
    case.check_open()
    gate = next((g for g in map(case.gate, ("attempt", "verify")) if g and g["hash"] == gate_hash), None)
    if gate is None:
        raise RuntimeError("this approval is for a state that no longer exists")
    edit = case.patch_hash(case.pending_edit()) if gate["edit"] else None
    case.log("decision", title=gate["title"], text=gate["text"], decision=decision, hash=gate_hash, edit=edit)
    if decision == "allow":
        case.approve(gate_hash)
        return {"status": "approved"}
    if decision == "cancelled":
        case.set_unasked()
        return {"status": "not_asked"}
    if decision == "deny" and gate["edit"]:
        case.set_pending(None)
        if len(refused := _refused_edits(case)) < MAX_REFUSED_EDITS:
            return {"status": "denied", "reason": "the edit was dropped; the fixer can propose another"}
        return {"status": "stopped", **case.close({"verdict": "failed", "reason": f"a person refused {len(refused)} edits to the paper's code"})}
    who = "a person said no" if decision == "deny" else "nobody answered"
    verdict = "failed" if case.last_attempt() else "not_attempted"
    return {"status": "stopped", **case.close({"verdict": verdict, "reason": f"{who} at: {gate['title']}"})}


def _run(case: Case, label: str, command: str, online: bool, timeout_s: float, execute, client: Ollama) -> container.Result:
    claim, spec = case.claim(), case.environment()
    logs = case.notes / "logs"
    logs.mkdir(exist_ok=True)
    tag, built = container.build(envspec.dockerfile(spec), logs / f"{label}-build.txt")
    if not built.ok:
        problem = NETWORK_FAILED if NETWORK.search(built.output[-6000:]) else INSTALL_FAILED
        return container.Result(built.code, report.install_errors(built.output), built.problem or problem)
    if online:
        try:
            downloads.place(case)
        except ConnectionError as err:
            return container.Result(1, str(err), NETWORK_FAILED)
    card, need = None, claim["needs"].get("vram_mib", 0)
    if need:
        card = gpu.pick(gpu.detect())
        if card is None:
            raise RuntimeError("no GPU found")
        try:
            card, unloaded = profiles.make_room(card, need, client)
        except OllamaError:  # Ollama is not running, so it holds no memory.
            card, unloaded = gpu.wait_for_free(card.uuid, need), []
        case.log("gpu", name=card.name, uuid=card.uuid, free_mib=card.free_mib, unloaded=unloaded)
    with tempfile.TemporaryDirectory(dir=case.folder) as folder:
        work, name = checkout(case, Path(folder) / "repo"), container.new_name()
        args = container.run_args(name, tag, work, case.folder / "cache", command, card and card.uuid, online,
                                  claim["needs"].get("ram_mb", 6000))
        return execute(args, timeout_s, logs / f"{label}.txt", name=name)


def can_retry(last: dict) -> bool:
    """Whether the same run can go better next time. A download that hit the time limit continues from the cache."""
    return last["problem"] == NETWORK_FAILED or last["problem"].startswith("stopped after")


@_one_at_a_time
def attempt(case: Case, execute=container.execute, client: Ollama | None = None) -> dict:
    check_ready(case, "attempt")
    case.check_gate("attempt")
    last = case.last_attempt() or {"number": 0, "total_seconds": 0}
    if edit := case.pending_edit():  # The gate above covered this exact edit.
        case.approve(case.patch_hash(edit))
        case.add_patch(edit)
        case.set_pending(None)
    claim, state, number, started = case.claim(), case.state(), last["number"] + 1, time.monotonic()
    command = claim["command"].replace("{seed}", "0")
    client = client or Ollama()
    result = _run(case, f"attempt-{number}", command, True, claim.get("timeout_s", 1200), execute, client)
    seconds = round(time.monotonic() - started)
    client.prepare_return()
    outcome = {"status": "ok" if result.ok else "error", "number": number, "problem": result.problem,
               "tail": result.output[-3000:], "errors": [] if result.ok else report.error_chain(result.output),
               "frames": [] if result.ok else report.frames(result.output)}
    total = last["total_seconds"] + seconds
    case.record_attempt({**outcome, "total_seconds": total, "state": state})
    if not result.ok and not can_retry(outcome):
        case.record_failure(state, f"attempt {number} failed: {report.error_line(result.output)}")
    case.log("attempt", number=number, code=result.code, problem=result.problem, seconds=seconds,
             **({} if result.ok else {"error": report.error_line(result.output)}))
    if not result.ok and (number >= MAX_ATTEMPTS or total >= MAX_RUN_SECONDS):
        case.close({"verdict": "failed", "reason": f"no clean run after {number} attempts and {total // 60} minutes"})
    return outcome


@_one_at_a_time
def verify(case: Case, execute=container.execute, client: Ollama | None = None) -> dict:
    """Run the frozen command again from a clean checkout, offline, and judge the output."""
    check_ready(case, "verify")
    case.check_gate("verify")
    claim, outputs, problem, client = case.claim(), [], "", client or Ollama()
    for number in range(claim["runs"]):
        command = claim["command"].replace("{seed}", str(number))
        result = _run(case, f"verify-{number + 1}", command, False, claim.get("timeout_s", 1200), execute, client)
        if not result.ok:
            problem = result.problem or f"run {number + 1} exited with code {result.code}"
            break
        outputs.append(result.output)
    client.prepare_return()
    judged = {"verdict": "failed", "reason": problem, "values": []} if problem else verdict.judge(claim, outputs)
    card = gpu.pick(gpu.detect())
    installed = container.packages(container.image_tag(envspec.dockerfile(case.environment())))
    return case.close(judged, gpu=card and card.as_dict(), host=platform.platform(), packages=installed)
