"""The actions agents can take. Each one works on the current case and returns plain data.

The plugin exposes these under the same names. `gate`, `decide` and `ended` belong to the plugin's
own hooks; no agent has a tool for them.
"""

from __future__ import annotations

import json
import re
import tempfile
from dataclasses import asdict
from pathlib import Path

from . import claims, gpu, guard, imports, probe, profiles, report, runs, triage
from .case import Case, edit_text
from .ollama import Ollama
from .verdict import shown

DEMOS = Path(__file__).resolve().parents[2] / "demos"
# What the lead does for each step, word for word. A small model follows this far better than a table in its prompt.
_SPAWN = 'Call sessions_spawn with agentId "{}" and task "{}" Then call sessions_yield.'
# When an agent comes back, OpenClaw offers the lead NO_REPLY, which sends nothing. Asked again and again after one real run, the
# lead took that offer in 12 of 24 tries. With these words, and with `do` as the last thing that it reads, in none of 30.
WAITS = "The user has not seen this yet and is waiting for it. "
STEPS = {
    "scout": _SPAWN.format("scout", "Submit one result of this paper to check."),
    "confirm": "Call repro_confirm. It asks the user whether this is the right result to check.",
    "reader": _SPAWN.format("reader", "Work out the environment for this paper."),
    "fixer": _SPAWN.format("fixer", "The last attempt failed. Submit one fix."),
    "report": "The check is over, but the user has to wait for the report. Do not write to them yet. " + _SPAWN.format("reporter", "Write the report."),
    "attempt": "Call repro_attempt.",
    "verify": "The code ran, but no result is confirmed yet, so do not tell the user one. Call repro_verify.",
    "done": WAITS + 'Reply to the user with exactly these words, and nothing else: "{}"',
}
# After a "no", OpenClaw tells the lead that this is final. It then wants to ask the user what to do, and the case stands still.
TURNED_DOWN = "The user does not want that edit, so the fixer has to find another one. Do not ask the user about it. "
WAIT = "A run of this case is still going on. Call repro_status. It answers when the run is over."
LAST = "For another paper, type /new first."
SHOW_EDIT = "You can decide on that edit yourself: type /new, then ask for {} in step mode."
# What the other three agents are told. An agent that is done must hear it, or it goes on looking for more to fix.
WORK = {
    "scout": "Call repro_submit_claim with one result from these lists. Take its command from `commands`, its value and quote from "
             "`results`, and its label from `labels`. All four must belong to the same experiment. Once it is accepted, stop.",
    "reader": "Submit the environment with repro_submit_environment. Once it is accepted, stop.",
    "fixer": "Submit one fix for the error in last_attempt. Once it is accepted, stop.",
    "report": "Submit the report with repro_submit_report, then stop.",
}
STOP = "Your part is done. Do not call another tool. Reply with one sentence that says what you did."
UNASKED = ("Do not call any tool now. Tell the user: the approval question could not be shown. Open this chat in Telegram, "
           "in the OpenClaw dashboard or with openclaw/run.sh chat, keep it open, and write: continue")
# OpenClaw does not send an agent on that has used a plugin's tools, so the reminder has to be the last thing that it reads.
SUBMIT = "Now call repro_submit_claim. Do not describe your choice in a reply first: nobody reads it, and a reply ends your work."
ASK = "Which result of the paper should I check"
ASK_USER = (WAITS + 'Write to the user: "Nothing was run: {reason}. ' + ASK + ', and which command prints it?" When they '
            "answer, call repro_start with `paper` {repo}, `mode` {mode}, and their answer in `wanted`.")
SURPRISES = (f"Nobody has tried this paper here before. A run stops after {claims.RUN_SECONDS // 60} minutes, when the GPU's memory is too small, or "
             "when the disk is nearly full")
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


def unknown_needs(card: gpu.Gpu | None, ram: int | None) -> dict:
    """For a paper nobody has measured: all of the machine that the experiment can have."""
    # Asking for most of the card makes the harness unload the agents' model first.
    return {"vram_mib": int(card.total_mib * 0.7) if card else 0, "ram_mb": max(4000, int((ram or 8000) * 0.8)), "cpu_path": True}


def open_draft(source: str, mode: str, wanted: str) -> tuple[Case, list[str]]:
    """A case for any paper with public code. What to check is still open."""
    known, text = claims.draft(source, wanted)
    card, ram = gpu.pick(gpu.detect()), probe.ram_mb()
    case = Case.draft(known, mode)
    needs = unknown_needs(card, ram)
    decision = triage.decide({**needs, "ram_mb": 0}, card, probe.disk_free_mb(Case.home()), mode == "step", ram)
    case.log("triage", **asdict(decision))
    if decision.status == "not_attempted":
        case.close({"verdict": "not_attempted", "reason": "; ".join(decision.reasons)})
        return case, decision.reasons
    try:
        runs.fetch(case)
    except RuntimeError as err:
        case.close({"verdict": "not_attempted", "reason": f"the repo could not be downloaded: {err}"})
        raise
    with tempfile.TemporaryDirectory() as folder:
        repo = runs.checkout(case, Path(folder) / "repo")
        missed = []
        try:
            if not known["title"]:
                # Without any title, a model thought one up from the repo's name.
                case.set_draft({**case.claim(), "title": claims.heading(repo)})
                if about := claims.paper_of(repo):
                    text = about["text"]
                    case.set_draft({**case.claim(), "paper": about["paper"], "title": about["title"]})
        except ConnectionError as err:
            missed = [f"{err}, so only results in the repo's README can be checked. For the tables in the paper, try again in a few minutes"]
        if not any(repo.rglob("*.py")) and not any(repo.rglob("*.ipynb")):
            case.close({"verdict": "not_attempted", "reason": "the repo has no Python code"})
            return case, []
    if text:
        (case.folder / claims.PAPER.lower()).write_text(text, encoding="utf-8")
    warnings = [*missed, *decision.reasons, SURPRISES] + ([busy] if (busy := profiles.busy(card, Ollama())) else [])
    case.warn(warnings)
    return case, warnings


def start(paper: str, mode: str, wanted: str = "", said: str = "", asked: bool = True) -> dict:
    """`paper` is a name from demos/, or a link to any paper's code on GitHub or to the paper on arXiv.

    `said` is what the user wrote since the last case, straight from OpenClaw. `mode` and `wanted` are what the lead made of that.
    `asked` is false if the user has written nothing since the lead last opened a case.
    """
    wanted = claims.own_words(said, wanted)
    known = {p.stem for p in DEMOS.glob("*.json")}
    demo = paper.strip().lower()
    link = None if demo in known else claims.link(paper) or paper.strip()
    try:
        previous = Case.current()
    except RuntimeError:
        previous = None
    same, claim = False, previous.claim() if previous else {}
    if previous and link:
        number = claims.ARXIV.search(paper)
        same = link == claim["repo"] or (number is not None and number[1] in claim["paper"])
    elif previous:
        same = claim["id"] == demo and not claim.get("open")
    if same and not asked:
        # The last message tells the user how to try again in step mode. A lead took that for its own orders, and its new case hid the verdict.
        return {"status": "rejected", "problems": ["the user has not asked for this paper again. Those words were for them, not for you"], **brief()}
    mode = claims.asked_mode(said, mode, claim["mode"] if same else "")
    if same and not previous.result() and claim["mode"] == mode and (not link or wanted[:300] in ("", previous.wanted())):
        return brief()  # Asked twice, or picked up again after a crash.
    if link:
        try:
            case, reasons = open_draft(paper, mode, wanted)
        except (ValueError, RuntimeError) as err:
            return {"status": "rejected", "problems": [str(err)], "do": f"Do not call another tool. Tell the user: {err}. These also work by "
                                                                       f"name: {', '.join(sorted(known))}."}
    else:
        case, decision = open_case(json.loads((DEMOS / f"{demo}.json").read_text(encoding="utf-8")), mode)
        reasons = decision.reasons
    if previous and not previous.result():
        # Every case ends with a verdict on disk, so none can be dropped quietly.
        previous.close({"verdict": "failed", "reason": f"abandoned: {link or demo} was started before this case finished"})
    case.make_current()
    return {**brief(), **({"tell_the_user": reasons} if reasons else {})}


def next_step(case: Case) -> str:
    """The one step that makes sense now. A small model follows this better than a flow chart."""
    last = case.last_attempt()
    if case.result():
        return "report" if case.is_frozen() and not (case.notes / "report.md").exists() else "done"
    if not case.is_frozen():
        return "confirm" if case.proposal() else "scout"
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


def _answer(case: Case) -> str:
    """The last message, word for word. When a small model wrote it, it gave the claimed number as the measured one."""
    claim, result = case.claim(), case.result()
    said, title = _result(result), claim.get("title") or claim["id"]
    tries = f"It took {result['attempts']} attempts. " if result["attempts"] > 1 else ""
    last = SHOW_EDIT.format(claim["repo"] if claim.get("open") else claim["id"]) if result.get("refused_edit") else LAST
    return (f"{report.VERDICTS[said['verdict']]}: {title}. {said['meaning']} {report.sentence(said['reason'])} {tries}{said['code']} "
            f"The full report is in {case.notes / 'report.md'}. {last}").replace('"', "'")


def _about(claim: dict) -> dict:
    # Without the title, a model made one up from the short name.
    title = claim.get("title") or claim["paper"]
    if "value" not in claim:
        return {"paper": title, "code": claim["repo"]}
    return {"paper": title, "claim": f"{claim['value']} (allowed gap {claim['tolerance']}). {claim.get('source', '')}"}


def brief(wait: bool = False) -> dict:
    """The lead's view: what to do now. Shown the error itself, a small model starts fixing it instead of delegating.

    With `wait`, it answers once no run is going on. Told to come back later, the lead asked again every second.
    """
    case = Case.current()
    if wait:
        case.wait()
    claim, last, step = case.claim(), case.last_attempt(), next_step(case)
    found = {"case": case.folder.name, **_about(claim), "attempts": last["number"] if last else 0, "next": step, "do": STEPS[step]}
    if step in ("confirm", "attempt", "verify") and case.was_unasked():
        found["do"] = UNASKED
    if step == "fixer" and case.was_turned_down():
        found["do"] = TURNED_DOWN + STEPS[step]
    if case.is_busy():
        found |= {"next": "wait", "do": WAIT}
    elif step == "done":
        found["result"] = _result(case.result())
        if case.is_frozen():
            found["do"] = STEPS["done"].format(_answer(case))
            # The plugin looks for these in what the lead then tells the user: the verdict, and the number or the start of the reason.
            result = case.result()
            why = shown(result["measured"], claim) if "measured" in result else result["reason"].replace('"', "'")[:40]
            found["must_say"] = [report.VERDICTS[result["verdict"]], why]
        else:
            found["do"] = WAITS + "Tell the user the `reason`. Then stop."
            if case.result().get("ask"):
                # After a "no", a lead asked whether to go on with the very number that had been turned down.
                why = "you turned the suggestion down" if (why := case.result()["reason"]).startswith("a person said no") else why
                found |= {"do": ASK_USER.format(reason=why, repo=claim["repo"], mode=claim["mode"]), "must_say": [ASK]}
    return {**{name: value for name, value in found.items() if name != "do"}, "do": found["do"]}


def _imports(case: Case) -> list[str]:
    with tempfile.TemporaryDirectory() as folder:
        return imports.outside(runs.checkout(case, Path(folder) / "repo"), case.claim()["command"])


def _choices(case: Case) -> dict:
    """What the scout picks from. A small model picks well from a list, and gets lost in a repo. What the user named comes alone."""
    wanted, text = case.wanted(), case.paper_text()
    with tempfile.TemporaryDirectory() as folder:
        repo = runs.checkout(case, Path(folder) / "repo")
        asked = claims.asked_command(repo, wanted)
        found = {"commands": [f"{asked}   (from the user's message{claims.unsaid(repo, asked)})"] if asked else claims.commands(repo),
                 "results": claims.asked_results(repo, text, wanted)}
        if not found["results"]:
            found["results"] = claims.results(repo)
            if sum(not line.startswith("Section ") for line in found["results"]) < 4:
                found["results"] += claims.paper_results(text, case.claim()["id"])
        run = [line.split("   (")[0] for line in found["commands"]]
        found |= {"labels": claims.labels_by_script(repo, run), "prints": claims.prints(repo, "\n".join(run))[:12]}
    return {**({"wanted": f"The user said: {wanted}"} if wanted else {}), **found, "then": SUBMIT}


def _reminder(case: Case) -> dict:
    return {"then": SUBMIT} if next_step(case) == "scout" else {}


def _in_package(name: str, called: str, takes: str) -> str:
    correct = (". Or, if `called_from` shows that the paper's code calls it in an old way, correct that call with repro_submit_edit. "
               f"{'`takes` shows what the installed version expects. ' if takes else ''}Keep every argument, and write its name before it, as in name=value") if called else ""
    return (f"the installed package {name}, not the paper's code. Its files cannot be read or edited. Change its version or the Python "
            f"version, or add a package that it needs, with repro_submit_environment{correct}")


def status() -> dict:
    case = Case.current()
    claim, last, result = case.claim(), case.last_attempt(), case.result()
    step = next_step(case)
    if not case.is_frozen():
        return {"do": WORK.get(step, STOP), "case": case.folder.name, **_about(claim), **(_choices(case) if step == "scout" else {})}
    found = {"do": WORK.get(step, STOP), "case": case.folder.name, **_about(claim), "command": claims.run_line(claim),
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
            called = runs.called_from(case, last)
            takes = runs.takes(case, last) if called else ""
            more = {"failed_at": _in_package(crash["package"], called, takes), "called_from": called, "takes": takes}
            found["last_attempt"] |= {name: said for name, said in more.items() if said}
        found["last_attempt"]["output_end"] = last["tail"][-2500:]
        if refused := runs.refused_edits(case):
            found["refused_by_the_user"] = refused
            found["do"] = "The user turned down the edits in `refused_by_the_user`. Submit a different fix for the error in last_attempt. Then stop."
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
    own = Case.current().paper_text()
    if own and path.strip("./").upper() == claims.PAPER.upper():
        return _part(claims.PAPER, own, start_line)
    with tempfile.TemporaryDirectory() as folder:
        repo = runs.checkout(Case.current(), Path(folder) / "repo")
        target = guard.resolve(repo, path)
        if target.is_dir():
            files = sorted(p.relative_to(repo).as_posix() for p in target.rglob("*") if p.is_file())
            example = next((f for f in files if Path(f).name.lower().startswith("readme")), files[0] if files else "README.md")
            # Without this, a small model asked for the same list 20 times in a row.
            return {"do": f'To see what is in a file, call repro_read with its path, such as {{"path": "{example}"}}',
                    "files": ([claims.PAPER] if own else []) + files[:MAX_FILES], "not_shown": max(0, len(files) - MAX_FILES)}
        if not target.is_file():
            raise ValueError(f"no such file: {path}")
        return _part(path, target.read_text(encoding="utf-8", errors="replace"), start_line)


def _part(path: str, content: str, start_line: int) -> dict:
    lines, first = content.splitlines(), max(1, start_line)
    text = "\n".join(lines[first - 1:first - 1 + MAX_LINES])[:MAX_CHARS]
    shown = first + text.count("\n")
    return {"path": path, "lines": f"{first}-{shown} of {len(lines)}", "text": text, **_reminder(Case.current())}


def search(text: str) -> dict:
    """Lines that contain the text, with their file and line number."""
    if not text.strip():
        raise ValueError("search text is empty")
    matches, plain = [], re.sub(r"\\([^\w\s])", r"\1", text)
    with tempfile.TemporaryDirectory() as folder:
        repo = runs.checkout(Case.current(), Path(folder) / "repo")
        for file in sorted(p for p in repo.rglob("*") if p.is_file() and p.stat().st_size < 2**20):
            content = file.read_bytes()
            if b"\0" in content:
                continue
            for number, line in enumerate(content.decode("utf-8", errors="replace").splitlines(), 1):
                if text.lower() in line.lower():
                    matches.append(f"{file.relative_to(repo).as_posix()}:{number}: {line.strip()[:160]}")
    matches += [f"{claims.PAPER}:{number}: {line.strip()[:160]}" for number, line in enumerate(Case.current().paper_text().splitlines(), 1)
                if text.lower() in line.lower()]
    if not matches and plain != text:  # Written as a pattern, such as checkpoint\['epoch'\].
        return search(plain)
    hint = {} if matches or not re.search(r"[.\])][*+]|\|", text) else {"note": "This looks for exact text, not for a pattern."}
    return {"matches": matches[:MAX_MATCHES], "not_shown": max(0, len(matches) - MAX_MATCHES), **hint, **_reminder(Case.current())}


def submit_claim(command: str = "", value: str = "", quote: str = "", label: str = "", not_found: str = "") -> dict:
    case = Case.current()
    if not_found and not re.search(r"\d", value):
        # Asked once more, because a small model gives up early.
        if next_step(case) == "scout" and case.first_time("nothing found", [case.folder.name]) and (listed := _choices(case))["results"]:
            asked = f"The user asked for this: {case.wanted()}. " if case.wanted() else ""
            line = next(line for line in listed["results"] if not line.startswith("Section "))
            return {"status": "rejected", "problems": [f"{asked}There are results to check, such as {line}"], "commands": listed["commands"][:8],
                    "do": "Submit one of them with the command that prints it. Only if none of the commands can print one of them, send `not_found` again."}
        return _done(runs.no_claim(case, not_found))
    return _done(runs.propose_claim(case, command, value, quote, label, unknown_needs(gpu.pick(gpu.detect()), probe.ram_mb())))


def confirm() -> dict:
    return {**runs.confirm(Case.current()), **brief()}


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
    runs.verify(Case.current())
    # The verdict itself comes with the report. Told now, the lead passed it on at once, with a number that it made up.
    return {"status": "checked", **brief()}


def submit_report(text: str) -> dict:
    case = Case.current()
    done = report.write(case, text)
    # The lead hears this reply first, so it should have the right words in it.
    return done if done["status"] == "rejected" else {**done, "do": f'Your part is done. Do not call another tool. Reply with exactly these words: "{_answer(case)}"'}


def ended(agent: str, outcome: str = "ok") -> dict:
    """An agent has stopped. If its step is still open, it has submitted nothing that counts."""
    case = Case.current()
    return runs.gave_up(case, agent, outcome) if {"report": "reporter"}.get(step := next_step(case), step) == agent else {"status": "done"}


def gate(action: str) -> dict | None:
    case = Case.current()
    if case.is_busy():
        return {"status": "error", "problems": [WAIT]}
    try:
        runs.check_ready(case, action)
    except RuntimeError:
        return None  # The call itself will refuse and explain why.
    found = case.gate(action)
    return None if found is None or case.is_approved(found["hash"]) else found


def decide(hash: str, decision: str) -> dict:
    return runs.decide(Case.current(), hash, decision)


TOOLS = {f.__name__: f for f in (start, brief, status, read, search, submit_claim, confirm, submit_environment, submit_edit, attempt, verify,
                                 submit_report, ended, gate, decide)}


def call(name: str, params: dict):
    """Run a tool. Problems the agent can act on come back as data, not as a crash."""
    profiles.spare_ram(Ollama())
    try:
        return TOOLS[name](**params)
    except (RuntimeError, ValueError, OSError, TypeError) as err:
        return {"status": "error", "problems": [re.sub(r"\s+", " ", str(err))[:600]]}
