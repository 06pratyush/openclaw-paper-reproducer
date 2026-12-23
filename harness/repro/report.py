"""The final report. The harness writes every number; the reporter agent only adds an explanation."""

from __future__ import annotations

import itertools
import json
import re
from decimal import Decimal
from pathlib import Path

from . import claims
from .case import Case, changes
from .verdict import apart, shown

VERDICTS = {"reproduced": "Reproduced", "did_not_match": "Did not match", "failed": "Failed", "not_attempted": "Not attempted"}
# Told to the agents in words: a small model that only saw "reproduced" wrote that a bug had been reproduced.
MEANING = {"reproduced": "The paper's result was confirmed: its code gives the claimed number, within the allowed gap.",
           "did_not_match": "The code runs, but gives a different number than the paper claims.",
           "failed": "No number was measured, so the paper's result is neither confirmed nor refuted.",
           "not_attempted": "Nothing was run, so the paper's result is neither confirmed nor refuted."}
NUMBER = re.compile(r"(?<![\w.])\d+(?:\.\d+)*(?!\w)")


def name(package: str) -> str:
    return re.split(r"[\[=<>~! ]", package)[0].lower().replace("_", "-")


def sentence(text: str) -> str:
    return text[:1].upper() + text[1:] + "." * (not text.endswith((".", "?", "!")))


def duration(seconds: int) -> str:
    return f"{seconds} s" if seconds < 120 else f"{seconds // 60} min"


UNBUILT = "pip could not build "
NO_COMPILER = re.compile(r"(cc|\+\+)'?:? (failed: |command )?(No such file|not found)|unable to execute '[\w-]*(cc|\+\+)'|No .*compiler.* found", re.I)


def _unbuilt(lines: list[str], start: int, look) -> list[str]:
    """Which packages pip gave up on, and what can be had instead. The error itself does not say it, and its traceback made agents add packages that cannot help."""
    if "subprocess-exited-with-error" not in lines[start]:
        return []
    failed = [found[1] for line in lines if (found := re.match(r"\s*Building wheel for ([^\s;(]+) .*finished with status 'error'", line))]
    failed = failed or [found[1] for line in reversed(lines[:start]) if (found := re.match(r"\s*Collecting ([^\s;(]+)", line))][:1]
    source = r"\s*(?:Downloading|Using cached) (?:\S*/)?([\w.-]+?)-(\d[\w.!+]*)\.(?:tar\.\w+|zip)\b"
    versions = {name(found[1]): found[2] for line in lines if (found := re.match(source, line))}
    fix = ("The build needs a compiler, so add build-essential to `apt`" if NO_COMPILER.search("\n".join(lines[start:]))
           else "Adding a pip package does not help, because pip builds each one on its own")
    told = []
    for package in dict.fromkeys(failed[:3]):
        version = versions.get(name(package))
        instead = version and look and look(name(package), version) or "Choose another version of it, or an older Python"
        told.append(f"{UNBUILT}{f'{name(package)}=={version}' if version else package}, and there is no ready-made file of it for this Python. {instead}. {fix}.")
    return told


def install_errors(output: str, look=None) -> str:
    """What pip or apt said went wrong. Docker's own summary quotes our Dockerfile, which only sends the fixer looking for it."""
    lines = [found[1] for line in output.splitlines() if (found := re.match(r"#\d+ [\d.]+ (.*)", line))]
    lines = [line for line in lines if line.strip() and not line.startswith("[notice]")]
    start = next((n for n, line in enumerate(lines) if re.match(r"\s*(ERROR|E|error): ", line)), max(0, len(lines) - 30))
    return "\n".join([*_unbuilt(lines, start, look), *lines[start:]] if lines else []) or output


def error_line(output: str) -> str:
    """The line that says most about a failure: Python's last error, or else pip's or apt's first.

    Errors while Python cleans up come after the real one, and are cut off.
    """
    main = output.split("\nException ignored in")[0]
    lines = [line.strip() for line in (main if "Error" in main else output).splitlines() if line.strip()]
    install = [line for line in lines if re.match(r"(ERROR|E|error): ", line)]
    # pip announces a failed build with this, and says what was wrong on a later line.
    install = [line for line in install if "subprocess-exited-with-error" not in line] or install
    chain = error_chain(main)
    if chain and chain[0].startswith(UNBUILT):
        return chain[0].split(". ")[0]
    return (chain[-1:] or install[:1] or lines[-1:] or ["no output"])[0][:200]


def error_chain(output: str) -> list[str]:
    """Python's error lines with the start of their message, oldest first.

    The cause of a chained error comes first, so when there are many, the first ones and the last are kept.
    """
    lines, found = output.splitlines(), []
    for number, line in enumerate(lines):
        if line.startswith(UNBUILT):
            found.append(line)
        elif re.match(r"\s*[\w.]*(Error|Exception|Interrupt)\b", line):
            message = itertools.takewhile(lambda text: re.match(r"\s+(?!File )\S", text), lines[number + 1:number + 3])
            found.append(" ".join(part.strip() for part in (line, *message))[:300])
    found = list(dict.fromkeys(found))
    return found if len(found) <= 4 else [*found[:3], found[-1]]


def frames(output: str) -> list[dict]:
    """The lines a crash passed through, with `path` for files of the paper's repo, which is mounted at /work, or `package`."""
    found = []
    for file, line, code in re.findall(r'^ *File "([^"\n]+)", line (\d+).*\n? *(.*)', output, re.M):
        package = re.search(r"/site-packages/(\w+)", file)
        found.append({"path": file.removeprefix("/work/") if file.startswith("/work/") else None, "package": package and package[1],
                      "file": file, "line": int(line), "code": code[:200]})
    return found[-30:]


def place(frame: dict) -> str:
    return f"{frame['path']} line {frame['line']}: {frame['code']}"


def _change(before: dict, now: dict) -> str:
    if not before:
        return f"Python {now['python']} with {', '.join(now.get('pip', []))}"
    said = [f"Python {before['python']} to {now['python']}"] if before["python"] != now["python"] else []
    for field in ("pip", "apt"):
        old, new = ({name(p): p for p in spec.get(field, [])} for spec in (before, now))
        said += [f"added {new[n]}" for n in new.keys() - old.keys()] + [f"removed {old[n]}" for n in old.keys() - new.keys()]
        said += [f"{old[n]} to {new[n]}" for n in old.keys() & new.keys() if old[n] != new[n]]
    said += [f"{k}={v}" for k, v in now.get("env", {}).items() if before.get("env", {}).get(k) != v]
    return ", ".join(sorted(said)) or "same packages, other settings"


def steps(case: Case, with_verdict: bool = False) -> list[str]:
    """What happened, in order, from the log alone."""
    said, environment = [], {}
    for event in case.events():
        kind = event["event"]
        if kind == "environment":
            said.append(f"Environment {'changed' if environment else 'chosen'}: {_change(environment, event['spec'])}")
            environment = event["spec"]
        elif kind == "claim proposed":
            said.append(f"Claim found: {event['value']}, in {event['source']}")
        elif kind == "data kept":
            said.append(f"Data that the code had saved in its own folder was kept for the next runs: {', '.join(event['folders'][:6])}")
        elif kind == "attempt":
            failed = f"failed. {event['problem'].capitalize()}: {event['error']}" if event["problem"] else f"failed: {event.get('error')}"
            said.append(f"Attempt {event['number']} {failed if 'error' in event else 'ran cleanly'}")
        elif kind == "edit proposed":
            if event["action"] == "gate" and case.claim()["mode"] == "auto":
                said.append(f"Edit to {event['path']} proposed but not applied, because auto mode refuses such edits: {event['reason']}")
                continue
            outcome = {"allow": "applied", "gate": "proposed", "refuse": "rejected"}[event["action"]]
            said.append(f"Edit to {event['path']} {outcome}: {event['reason']}")
        elif kind == "interrupted":
            run = event["label"].replace("attempt-", "Attempt ").replace("verify-", "Check run ")
            said.append(f"{run} was stopped from outside after {duration(event['seconds'])}, so it counts neither for nor against the paper")
        elif kind == "verdict" and with_verdict:
            said.append(f"{VERDICTS[event['verdict']]}. {sentence(event['reason'])}")
        elif kind == "nothing submitted":
            said.append(f"The {event['agent']} agent stopped without submitting anything")
        elif kind == "decision":
            answer = {"allow": "A person approved", "deny": "A person refused"}.get(event["decision"], "Nobody answered")
            said.append(f"{answer}: {event['title']}")
    return said


def facts(result: dict) -> str:
    claim, environment = result["claim"], result["environment"] or {}
    rows = [("Paper", claim["paper"]), ("Code", f"{claim['repo']} at `{claim['commit'][:12]}`"), ("Command", f"`{claims.run_line(claim)}`"),
            ("Claimed", f"{claim['value']}, allowed gap {claim['tolerance']}" + (f", {why}" if (why := claim.get("tolerance_from")) else ""))]
    if claim.get("open"):
        rows += [("Claim found in", claim["source"]), ("Claim chosen by", f"{claim.get('claim_from', 'an agent')}, then confirmed by a person"),
                 ("Command chosen by", claim["command_from"]), ("Read from the output", f"the last number after `{claim['metric']['label']}`")]
        rows += [(title, claim[key]) for title, key in (("Default in the code", "defaults"), ("Doubtful", "doubt")) if claim.get(key)]
    if "measured" in result:
        rows += [("Measured", f"{shown(result['measured'], claim)}, {apart(result['gap'], claim)}{' than claimed' if float(result['gap']) else ' as claimed'}"),
                 ("Offline runs", ", ".join(result["values"]))]
    rows += [("Attempts before the check", f"{result['attempts']}, {duration(result['attempt_seconds'])}"),
             ("Mode", claim["mode"])]
    if environment:
        installed = {name(p): p for p in result.get("packages", [])}
        pip = [installed.get(name(p), p) for p in environment.get("pip", [])]
        rows.append(("Environment", f"Python {environment['python']}: {' '.join(pip)}"))
        if environment.get("env"):
            rows.append(("Environment variables", " ".join(f"{k}={v}" for k, v in environment["env"].items())))
        if environment.get("apt"):
            rows.append(("System packages", " ".join(environment["apt"])))
    if result.get("gpu"):
        rows.append(("GPU", result["gpu"]["name"]))
    lines = [f"# {claim['id']}: {VERDICTS[result['verdict']]}", "", sentence(result["reason"]), "", "| | |", "| --- | --- |"]
    lines += [f"| {title} | {str(value).replace('|', chr(92) + '|')} |" for title, value in rows]
    edits = [("Edits to the paper's code", result["patches"])]
    if result.get("refused_edit"):
        edits.append(("Edit that was refused", [result["refused_edit"]]))
    for title, patches in edits:
        if patches:
            lines += ["", f"## {title}"]
        for patch in patches:
            lines += ["", f"`{patch['path']}` ({patch['category']})", "", "```diff",
                      *changes(patch), "```"]
    return "\n".join(lines)


def _facts_and_steps(case: Case) -> str:
    happened = steps(case)
    return facts(case.result()) + ("\n\n## Steps\n\n" + "\n".join(f"{n}. {step}" for n, step in enumerate(happened, 1)) if happened else "")


def write(case: Case, text: str) -> dict:
    if case.result() is None:
        raise RuntimeError("there is no verdict to report yet")
    table = _facts_and_steps(case)
    # Without times and hashes, which would make almost any number look known.
    history = json.dumps([{k: v for k, v in event.items() if k not in ("time", "hash")} for event in case.events()])
    def same(number: str):  # 84.0 is 84.000, but 1.10 is not version 1.1.0.
        return number if number.count(".") > 1 else Decimal(number)

    known = {same(number) for number in NUMBER.findall(table + history)}
    unknown = sorted(number for number in set(NUMBER.findall(text)) if same(number) not in known)
    if unknown:
        return {"status": "rejected", "problems": [f"these numbers are not in the case record: {', '.join(unknown)}. Leave them out"]}
    full = f"{table}\n\n## In short\n\n{text.strip()}\n\n*Written by a local model. Everything above this section comes from the harness.*\n"
    (case.notes / "report.md").write_text(full, encoding="utf-8")
    return {"status": "saved"}


def _without_claim(case: Case) -> str:
    """The record of a case that never got a confirmed claim. No agent writes a report then, but the try still counts."""
    result, claim = case.result(), case.claim()
    tried = [f"Suggestion turned down: {e['command']}, {e['value']!r}, {e['label']!r}. {sentence(e['reason'][:300])}" for e in case.events()
             if e["event"] in ("claim not usable", "claim doubted")]
    rows = [f"Code: {claim['repo']}", f"Mode: {claim['mode']}"] + ([f"Asked for: {claim['wanted']}"] if claim.get("wanted") else [])
    happened = [f"{line} ({times} times)" if (times := tried.count(line)) > 1 else line for line in dict.fromkeys(tried)] + steps(case)
    return "\n".join([f"# {claim['id']}: {VERDICTS[result['verdict']]}", "", sentence(result["reason"]), "", *(f"- {row}" for row in rows)]
                     + (["", "## Steps", "", *(f"{n}. {step}" for n, step in enumerate(happened, 1))] if happened else [])) + "\n"


def publish(case: Case, samples: Path) -> Path:
    """Copy the record of a finished case. A second run gets a number and stands next to the first, so a bad one cannot be swapped."""
    result, written = case.result(), case.notes / "report.md"
    dropped = result is not None and result["reason"].startswith("abandoned")  # Then no agent is asked for a report.
    if result is None or (case.is_frozen() and not written.exists() and not dropped):
        raise RuntimeError("only a case with a verdict and a report can be published")
    text = written.read_text(encoding="utf-8") if written.exists() else _facts_and_steps(case) + "\n" if case.is_frozen() else _without_claim(case)
    base = f"{result['claim']['id']}-{result['claim']['mode']}"
    for target in (samples / (base if n == 1 else f"{base}-{n}") for n in itertools.count(1)):
        if not target.exists():
            break
        if json.loads((target / "run.json").read_text(encoding="utf-8"))["case"] == case.folder.name:
            raise RuntimeError(f"this case is already published: {target}")

    def clean(value):  # The GPU's serial number identifies the machine and proves nothing.
        return {k: clean(v) for k, v in value.items() if k != "uuid"} if isinstance(value, dict) else value

    target.mkdir(parents=True)
    (target / "report.md").write_text(text, encoding="utf-8")
    (target / "run.json").write_text(json.dumps({"case": case.folder.name, **clean(result)}, indent=2) + "\n", encoding="utf-8")
    (target / "attempts.jsonl").write_text("".join(json.dumps(clean(e)) + "\n" for e in case.events()), encoding="utf-8")
    return target
