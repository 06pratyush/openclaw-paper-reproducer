"""The steps of a case: propose an environment or an edit, attempt, verify."""

from __future__ import annotations

import os
import platform
import re
import shutil
import subprocess
import tempfile
import time
from functools import partial, wraps
from pathlib import Path

from . import claims, container, downloads, envspec, gpu, guard, imports, notebook, profiles, pypi, report, verdict
from .case import MAX_TEXT, Case, as_code, check_claim, digest, edit_question, edit_text
from .ollama import Ollama, OllamaError

MAX_ATTEMPTS = 6
MAX_REFUSED_EDITS = 3
MAX_CLAIM_TRIES = 8
MAX_EMPTY_HANDED = 3
MAX_RUN_SECONDS = 90 * 60
INSTALL_FAILED = "the packages could not be installed"
NETWORK_FAILED = "a download failed"
NETWORK = re.compile(r"name resolution|Could not resolve|failed to resolve source metadata|i/o timeout|TLS handshake timeout|"
                     r"Read timed out|Connection reset|Connection broken|Network is unreachable", re.I)
# The harness installs packages itself and never reads these, so changing one has no effect.
INSTALL_FILES = re.compile(r"(.*/)?(requirements[^/]*\.txt|environment[^/]*\.ya?ml|Dockerfile|Pipfile|pyproject\.toml|setup\.(py|cfg))")


GPU_FULL = re.compile(r"CUDA out of memory|CUDA error: out of memory|OutOfMemoryError|RESOURCE_EXHAUSTED: Out of memory", re.I)
# For code that nobody prepared: find the repo's own packages without installing them, and never wait for a login or a window.
PREPARE = ("export PYTHONPATH=/work:/work/src PYTHONUNBUFFERED=1 WANDB_MODE=disabled MPLBACKEND=Agg "
           # Since version 2.6, PyTorch refuses to load a whole saved model, because it may contain code. In here, that code runs anyway.
           "TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1; ")
OFFLINE = "export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1; "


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


def _new_files(case: Case, work: Path) -> list[str]:
    """What a run added to its copy of the repo."""
    listed = _git(work, f"--git-dir={fetch(case)}", f"--work-tree={work}", "ls-files", "--others", "-z", index=work.with_name(work.name + ".index"))
    return [name for name in listed.split("\0") if name]


@_one_at_a_time
def propose_claim(case: Case, command: str = "", value: str = "", quote: str = "", label: str = "", needs: dict | None = None) -> dict:
    """An agent's choice of what to check, tested against the repo and the paper."""
    case.check_open()
    if case.is_frozen():
        raise RuntimeError("the claim is already frozen and cannot change")
    with tempfile.TemporaryDirectory() as folder:
        found, problems = claims.build(case.claim(), checkout(case, Path(folder) / "repo"), case.paper_text(), needs or {}, command, value, quote, label)
    if found:
        unsure = found["doubt"]
        problems = check_claim(found)
        # Only once, because names can differ for the same thing. After that a person decides, and sees the doubt.
        if not problems and unsure and case.first_time("claim doubt", [found["command"], found["value"], found["metric"]["label"]]):
            case.log("claim doubted", command=command, value=value, label=label, reason=unsure)
            return {"status": "rejected", "problems": [f"these do not seem to belong together: {unsure}"],
                    "do": "Correct the claim and call repro_submit_claim again. If you are sure that it is right, send the same one again."}
        if not problems and len(as_code(claims.question(found, 0))) > MAX_TEXT:
            problems = ["a person must be able to read the whole claim, and it is too long. Choose a shorter command or label"]
    if problems:
        case.log("claim not usable", command=command, value=value, quote=quote[:300], label=label, reason="; ".join(problems)[:600])
        if sum(e["event"] == "claim not usable" for e in case.events()) >= MAX_CLAIM_TRIES:
            return {"status": "stopped", **case.close(
                {"verdict": "not_attempted", "reason": "no claim was found that could be checked against the repo"}, ask=True)}
        return {"status": "rejected", "problems": problems}
    case.propose(found)
    case.log("claim proposed", **{k: found[k] for k in ("command", "value", "tolerance", "source")}, label=found["metric"]["label"])
    return {"status": "accepted"}


@_one_at_a_time
def no_claim(case: Case, reason: str) -> dict:
    case.check_open()
    if case.is_frozen():
        raise RuntimeError("the claim is already frozen and cannot change")
    return {"status": "stopped", **case.close({"verdict": "not_attempted", "reason": f"nothing to check was found: {' '.join(reason.split())[:200]}"}, ask=True)}


@_one_at_a_time
def gave_up(case: Case, agent: str, outcome: str = "ok") -> dict:
    """An agent came back without a submission. After a few times nobody will, and the user must not wait for ever."""
    state = case.state()
    case.log("nothing submitted", agent=agent, state=state, outcome=outcome)
    if sum(e["event"] == "nothing submitted" and (e["agent"], e["state"]) == (agent, state) for e in case.events()) < MAX_EMPTY_HANDED:
        return {"status": "open"}
    if agent == "reporter":
        return report.write(case, "The agent that explains the result submitted nothing.")
    if agent == "fixer":
        judged = {"verdict": "failed", "reason": f"the agents found no fix. {case.failure(state) or 'The last attempt failed'}"}
    else:
        judged = {"verdict": "not_attempted", "reason": "the agents " + (
            "submitted no result to check" if agent == "scout" else "submitted no environment for this code")}
    return {"status": "stopped", **case.close(judged, ask=agent == "scout")}


@_one_at_a_time
def confirm(case: Case) -> dict:
    """Freeze the claim that a person has just said yes to."""
    check_ready(case, "confirm")
    case.check_gate("confirm")
    case.freeze(case.proposal())
    case.log("claim frozen", value=case.claim()["value"], command=case.claim()["command"])
    return {"status": "frozen"}


@_one_at_a_time
def propose_environment(case: Case, changes: dict) -> dict:
    """Fields left out keep their current value, and so do variables left out of `env`. An empty value removes one."""
    case.check_open()
    _need_claim(case)
    now = case.environment() or {}
    if isinstance(changes.get("env"), dict):  # If a second variable replaced the first, its error would come back.
        changes = {**changes, "env": {name: value for name, value in {**now.get("env", {}), **changes["env"]}.items() if value != ""}}
    spec = {name: value for name, value in {**now, **changes}.items() if value}
    problems = envspec.validate(spec)
    if own := [name for name in spec.get("env", {}) if name not in envspec.ENV] if not problems else []:
        with tempfile.TemporaryDirectory() as folder:
            read = imports.variables(checkout(case, Path(folder) / "repo"))
        problems = [f"the paper's code never reads the environment variable {name}" for name in own if name not in read]
    if problems:
        return {"status": "rejected", "problems": problems}
    if failed := case.failure(case.state(spec)):
        return {"status": "rejected", "problems": [f"{failed}. That was with exactly this environment, so change what this error names"]}
    if case.environment() and case.state(spec) == case.state():
        return {"status": "rejected", "problems": ["this is already the environment; change something"]}
    if same := _changes_nothing(case, spec):
        return {"status": "rejected", "problems": [same]}
    case.set_environment(spec)
    case.log("environment", spec=spec)
    return {"status": "accepted"}


def _changes_nothing(case: Case, spec: dict) -> str | None:
    """Why this environment would be the one that has just failed. When 2.7 is installed, a small model likes to ask for "package>=2.4"."""
    now, last = case.environment(), case.last_attempt()
    if not now or not last or last["state"] != case.state() or last["problem"] or any(now.get(k) != spec.get(k) for k in now.keys() | spec.keys() if k != "pip"):
        return None
    old, new = ({report.name(p): p for p in x.get("pip", [])} for x in (now, spec))
    rules = {name: rule for name, rule in new.items() if rule != old.get(name)}
    # If a package is gone, or had an upper limit before, pip may choose other versions now.
    if not old.keys() <= new.keys() or any(re.search(r"[<=~!@\[]", old.get(name, "").replace(">=", "")) for name in rules):
        return None
    have = container.met(container.image_tag(envspec.dockerfile(now)), list(rules.values()))
    if not have:
        return None
    return (f"this would change nothing: {', '.join(have)} is installed already and fits {', '.join(rules.values())}. Ask for an older version with ==, "
            "or, if the paper's code calls the package in an old way, correct that call with repro_submit_edit")


@_one_at_a_time
def propose_edit(case: Case, path: str, old: str, new: str) -> dict:
    case.check_open()
    _need_claim(case)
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
        if (lost := _drops(last, case.state(), path, text, old, new)) and case.first_time("dropped argument", [path, old, new]):
            problem = f"this edit leaves out {', '.join(lost)[:200]}, so the paper's code would compute something else"
            case.log("edit not usable", path=path, old=old, new=new, reason=problem)
            expects = f" The installed version is {said}." if (said := takes(case, last)) else ""
            return {"status": "rejected", "problems": [problem], "do": f"Keep it, and write its name before it, as in name={lost[0][:80]}.{expects} "
                                                                      "Only if it has nothing for this, send the same edit again."}
        decision = guard.judge_edit(repo, path, old, new, claim["value"], set(claim.get("eval_files", [])))
    crash = _in_repo(last)[-1:]
    at_crash = bool(crash) and crash[0]["path"] == path and guard.touches(old, new, _first_line(text, old), guard.statement(text, crash[0]["line"]))
    patch = {"path": path, "old": old, "new": new, "action": decision.action, "category": decision.category, "at_crash": at_crash}
    patch_hash = case.patch_hash(patch)
    if decision.action == "gate" and claim["mode"] != "auto" and (size := len(as_code(edit_question(patch)))) > MAX_TEXT:
        problem = (f"a person must approve this edit and see every change. That takes {size} characters, and the most is {MAX_TEXT}. "
                   f"Change fewer lines: only what the error needs.{_where_it_stopped(last, path, text)}")
        case.log("edit not usable", path=path, old=old, new=new, reason=problem)
        return {"status": "rejected", "problems": [problem]}
    result = digest([path, guard.apply(text, old, new)])
    refused = [e.get("result") for e in _refused_edits(case)]
    case.log("edit proposed", hash=patch_hash, **patch, reason=decision.reason, result=result)
    if decision.action == "refuse":
        return {"status": "rejected", "problems": [decision.reason]}
    if decision.action == "allow":
        case.add_patch(patch)
        return {"status": "accepted", "category": decision.category}
    if claim["mode"] == "auto":
        reason = f"needs an edit that auto mode refuses: {decision.reason}"
        return {"status": "refused", **case.close({"verdict": "failed", "reason": reason}, refused_edit=patch)}
    if result in refused:  # The same change, even if it was cut out of the file differently.
        return {"status": "rejected", "problems": ["a person has already refused exactly this edit. Propose a different one"]}
    case.set_pending(patch)
    return {"status": "waiting", "reason": f"a person decides before the next attempt: {decision.reason}"}


KEY = r"\w+\[\s*['\"](\w+)['\"]\s*\]"


def related(case: Case, crash: dict) -> list[str]:
    """What the rest of the file says about the line that crashed. A small model does not go and look for it.

    A line that reads the same missing key would crash next, and an option's default is the value to use without that key.
    """
    found = []
    with tempfile.TemporaryDirectory() as folder:
        repo = checkout(case, Path(folder) / "repo")
        file = guard.resolve(repo, crash["path"])
        if not file.is_file():  # Something that the run itself wrote.
            return []
        text = file.read_text(encoding="utf-8", errors="replace")
        for name in re.findall(r"environ\[\s*['\"](\w+)['\"]\s*\]", crash["code"]):
            sets = [f"{path.relative_to(repo).as_posix()} has: {line.strip()[:120]}" for path in [*sorted(repo.rglob("*.sh")), *claims.readmes(repo)]
                    for line in path.read_text(encoding="utf-8", errors="replace").splitlines() if re.search(rf"\b{name}=", line)]
            found.append(f"{name} is an environment variable that nobody has set. Set it with repro_submit_environment, in `env`, to a folder of the "
                         f"repo. The repo is at /work, so its folder data is /work/data. {'. '.join(sets[:2])}".strip())
    lines = [(n, line.strip()[:160]) for n, line in enumerate(text.splitlines(), 1) if n != crash["line"]]
    if variable := re.match(r"[\w.]*?(\w+)\s*=[^=]", crash["code"]):
        name = variable[1].replace("_", "[_-]")  # --start-epoch on the command line is start_epoch in the code
        found += [f"line {n} gives {variable[1]} the value {got[1]} when nothing else sets it: {line}" for n, line in lines
                  if (got := re.search(rf"--{name}\b.*default\s*=\s*([^,)]+)", line))]
    found += [f"line {n} reads {key} too, so it would crash next: {line}" for key, n, line in _same_key(text, crash)]
    return found[:6]


def _in_repo(last: dict | None) -> list[dict]:
    return [frame for frame in (last or {}).get("frames", []) if frame["path"]]


def _drops(last: dict | None, state: str, path: str, text: str, old: str, new: str) -> list[str]:
    """What an edit takes away from a call that crashed inside a package. An error in the paper's own line may well need that."""
    crash = _in_repo(last)[-1:]
    if not crash or last["state"] != state or crash[0]["path"] != path or last["frames"][-1]["path"]:
        return []
    return guard.left_out(text, crash[0]["line"], old, new)


def _first_line(text: str, old: str) -> int:
    return text[:text.index(old)].count("\n") + 1


def called_from(case: Case, last: dict) -> str:
    """The statement of the paper's code that a crash inside a package came from. Python shows only its first line, and a fix needs the whole call."""
    if not (found := _in_repo(last)) or re.match(r"\s*(import|from)\b", found[-1]["code"]):
        return ""
    with tempfile.TemporaryDirectory() as folder:
        file = guard.resolve(checkout(case, Path(folder) / "repo"), found[-1]["path"])
        if not file.is_file():
            return ""
        text = file.read_text(encoding="utf-8", errors="replace")
    lines = guard.statement(text, found[-1]["line"])
    code = "\n".join(text.splitlines()[lines.start - 1:lines.stop - 1])
    return f"{found[-1]['path']} line {lines.start}{f' to {lines.stop - 1}' if len(lines) > 1 else ''}:\n{code[:800]}"


def takes(case: Case, last: dict) -> str:
    """What the function that the paper's code called takes now. Without that, a small model drops the argument that is in the wrong place."""
    frames = last["frames"]
    after = max((n for n, frame in enumerate(frames) if frame["path"]), default=len(frames)) + 1
    places = [(frame["file"], frame["line"]) for frame in frames[after:after + 4]]
    return container.takes(container.image_tag(envspec.dockerfile(case.environment())), places) if places else ""


def _misses_the_crash(last: dict | None, state: str, path: str, text: str, old: str, new: str) -> str | None:
    """Whether the same error would come back after this edit, as far as one can tell without running it."""
    crash = _in_repo(last)
    if not crash or last["state"] != state:
        return None
    first = _first_line(text, old)
    changed = range(first, first + max(1, len(old.splitlines())))
    if not any(f["path"] == path and not set(guard.statement(text, f["line"])).isdisjoint(changed) for f in crash):
        return f"the run stopped at {report.place(crash[-1])}. This edit does not change that line, so the same error would come back."
    if path != crash[-1]["path"] or not any(e.startswith("KeyError") for e in last["errors"]):
        return None
    for key, n, line in _same_key(text, crash[-1]):
        if "setdefault" in new or re.search(re.escape(key) + r"\s*=[^=]", new):
            continue  # The edit adds the key, so later lines can read it.
        if n not in changed and n > crash[-1]["line"]:
            return f"line {n} reads {key} too, so the same error would come back there: {line}. Replace all these lines in one edit."
    return None


def _same_key(text: str, crash: dict) -> list[tuple[str, int, str]]:
    """The other lines of the file that read what the crashed line could not find, each with the key and its number."""
    return [(key[0], n, line.strip()[:160]) for key in re.finditer(KEY, crash["code"])
            for n, line in enumerate(text.splitlines(), 1) if n != crash["line"] and key[0] in line]


def _where_it_stopped(last: dict | None, path: str, text: str) -> str:
    """Which lines an edit is about, for an agent that wants to change too many."""
    crash = [f for f in _in_repo(last)[-1:] if f["path"] == path]
    if not crash:
        return ""
    more = "".join(f", and line {n} reads {key} too: {line}" for key, n, line in _same_key(text, crash[0])[:2])
    return f" The run stopped at line {crash[0]['line']}: {crash[0]['code'][:160]}{more}. Copy every other line without a change"


def _need_claim(case: Case) -> None:
    if not case.is_frozen():
        raise RuntimeError("the user has not confirmed yet which claim to check")


def check_ready(case: Case, action: str) -> None:
    """Whether `action` makes sense now, apart from approval. A person is only asked about steps that can run."""
    case.check_open()
    if action == "confirm":
        if case.is_frozen() or not case.proposal():
            raise RuntimeError("there is no claim to confirm")
        return
    _need_claim(case)
    last = case.last_attempt()
    if action == "verify":
        if not last or last["status"] != "ok" or last["state"] != case.state():
            raise RuntimeError("the current environment and edits have not had a successful attempt yet")
        return
    if case.environment() is None:
        raise RuntimeError("no environment has been submitted yet")
    if last and last["state"] == case.state() and not can_retry(last):
        raise RuntimeError(f"nothing has changed since attempt {last['number']}")


def _refused_edits(case: Case) -> list[dict]:
    """The edits that a person has turned down. None is asked about twice, so this is also the number of times they said no."""
    refused = {e["edit"] for e in case.events() if e["event"] == "decision" and e["decision"] == "deny" and e.get("edit")}
    return list({e["hash"]: e for e in case.events() if e["event"] == "edit proposed" and e["hash"] in refused}.values())


def refused_edits(case: Case) -> list[str]:
    """For the fixer. Not knowing them, it proposes them again."""
    return [edit_text(e) for e in _refused_edits(case)]


def decide(case: Case, gate_hash: str, decision: str) -> dict:
    """Record a person's answer. Only the plugin's approval hook and the terminal call this.

    "cancelled" means the question never reached anyone, or the run was stopped while it was open. The
    step stays unapproved and can be asked again. "timeout" means nobody answered, which ends the case.
    """
    case.check_open()
    gate = next((g for g in map(case.gate, ("confirm", "attempt", "verify")) if g and g["hash"] == gate_hash), None)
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
    return {"status": "stopped", **case.close({"verdict": verdict, "reason": f"{who} at: {gate['title']}"}, ask=not case.is_frozen())}


def _run(case: Case, label: str, command: str, online: bool, timeout_s: float, execute, client: Ollama) -> container.Result:
    claim, spec = case.claim(), case.environment()
    logs = case.notes / "logs"
    logs.mkdir(exist_ok=True)
    tag, built = container.build(envspec.dockerfile(spec), logs / f"{label}-build.txt")
    if not built.ok:
        problem = NETWORK_FAILED if NETWORK.search(built.output[-6000:]) else INSTALL_FAILED
        said = report.install_errors(built.output, partial(pypi.ready_made, python=spec["python"]))
        return container.Result(built.code, said, built.problem or problem)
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
        work, name, cache = checkout(case, Path(folder) / "repo"), container.new_name(), case.folder / "cache"
        if unknown := claim.get("open", False):
            command = PREPARE + ("" if online else OFFLINE) + command
            downloads.put_back(case, work)
            if not online:  # Some libraries must write lock files next to their data, so each check gets its own copy.
                cache = Path(folder) / "cache"
                shutil.copytree(case.folder / "cache", cache, symlinks=True)
        args = container.run_args(name, tag, work, cache, command, card and card.uuid, online,
                                  claim["needs"].get("ram_mb", 6000), own_cache=unknown and not online)
        started = time.monotonic()
        try:
            result = execute(args, timeout_s, logs / f"{label}.txt", name=name)
        except BaseException:  # The user pressed Esc, or OpenClaw stopped the turn. It says nothing about the paper, but the record shows it.
            case.log("interrupted", label=label, seconds=round(time.monotonic() - started))
            raise
        # A run that was cut off may leave half a file behind.
        if unknown and online and not result.problem and not NETWORK.search(result.output[-6000:]):
            if kept := downloads.keep_data(case, work, _new_files(case, work)):
                case.log("data kept", folders=kept)
        return result


def can_retry(last: dict) -> bool:
    """Whether the same run can go better next time. A download that hit the time limit continues from the cache."""
    return last["problem"] == NETWORK_FAILED or last["problem"].startswith("stopped after")


def _out_of_reach(case: Case, result: container.Result, last: dict, state: str) -> str | None:
    """Why no fix can help an unknown paper on this machine. The command is frozen, so an agent cannot make it smaller."""
    claim = case.claim()
    if result.problem == container.DISK_FULL:
        return f"{result.problem}; {container.MIN_DISK_MB} MB have to stay free"
    if not claim.get("open"):
        return None
    if GPU_FULL.search(result.output[-20000:]):
        card = gpu.pick(gpu.detect())
        return f"the paper's command needs more GPU memory than {card.name} has" if card else "the paper's command ran out of GPU memory"
    if result.code == 137 and not result.problem:
        return f"the paper's command needs more than {claim['needs'].get('ram_mb')} MB of system memory"
    if result.problem.startswith("stopped after") and last.get("state") == state and last.get("problem") == result.problem:
        more = ". Starting with REPRO_RUN_MINUTES=60 allows an hour" if claim["timeout_s"] < 3600 else ""
        return f"the paper's command was not finished after {claim['timeout_s'] // 60} minutes, twice{more}"
    if result.ok:
        try:
            verdict.read_metric(result.output, claim["metric"])
        except ValueError as err:
            lines = [line.strip()[:150] for line in result.output.splitlines() if claims.RESULT.search(line) and re.search(r"\d", line)]
            return f"the command ran without an error, but {err}. Its last results: {' / '.join(lines[-2:]) or 'none'}"
    return None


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
    command = claims.run_line(claim).replace("{seed}", "0")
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
    installs = sum(e["event"] == "attempt" and e["problem"] == INSTALL_FAILED for e in case.events())  # These say nothing about the code.
    if hopeless := _out_of_reach(case, result, last, state):
        case.close({"verdict": "failed", "reason": hopeless})
    elif not result.ok and (max(installs, number - installs) >= MAX_ATTEMPTS or total >= MAX_RUN_SECONDS):
        case.close({"verdict": "failed", "reason": f"no clean run after {number} attempts and {report.duration(total)}"})
    return outcome


@_one_at_a_time
def verify(case: Case, execute=container.execute, client: Ollama | None = None) -> dict:
    """Run the frozen command again from a clean checkout, offline, and judge the output."""
    check_ready(case, "verify")
    case.check_gate("verify")
    claim, outputs, problem, client = case.claim(), [], "", client or Ollama()
    for number in range(claim["runs"]):
        command = claims.run_line(claim).replace("{seed}", str(number))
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
