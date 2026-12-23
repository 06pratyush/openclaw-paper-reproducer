"""One reproduction case on disk. Only the harness writes to `sealed/`."""

from __future__ import annotations

import difflib
import functools
import hashlib
import json
import os
import re
import time
from contextlib import contextmanager
from decimal import Decimal, InvalidOperation
from pathlib import Path

from . import claims

try:
    import fcntl
except ImportError:  # Windows, where only the tests run.
    fcntl = None

REQUIRED = {"id", "paper", "repo", "commit", "command", "metric", "value", "tolerance", "runs", "deterministic", "needs"}
# OpenClaw shows at most this much of an approval request.
MAX_TITLE, MAX_TEXT = 80, 512


def digest(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def changes(patch: dict, keep: int | None = None) -> list[str]:
    """Every line an edit changes. "..." stands for lines that stay the same.

    With `keep`, for a person who has to decide: old and new lines that belong together stand next to each other, a line that only
    moved is shown once, and "..." also stands for a start or end that both lines share, except for about `keep` characters of it.
    """
    old, new = patch["old"].splitlines(), patch["new"].splitlines()
    parts = [(kind == "equal", old[a:b], new[c:d]) for kind, a, b, c, d in difflib.SequenceMatcher(None, old, new, autojunk=False).get_opcodes()]
    # The indentation that all of them share only takes up room.
    spare = min((len(x) - len(x.lstrip(" ")) for same, *lines in parts if not same for x in sum(lines, []) if x.strip()), default=0)
    shown = []
    for same, *lines in parts:
        before, after = ([x[spare:] for x in part] for part in lines)
        if same:
            shown += ["..."]
        elif keep is None or len(before) + len(after) > 60:  # So many lines never fit.
            shown += [f"- {x}" for x in before] + [f"+ {x}" for x in after]
        else:
            shown += _side_by_side(before, after, keep)
    return shown


def _side_by_side(old: list[str], new: list[str], keep: int) -> list[str]:
    """Each old line next to the new one that took its place, in the order that lets the most shared text be left out."""
    @functools.cache
    def rest(i: int, j: int) -> tuple[int, int, tuple[str, ...]]:
        if i == len(old) or j == len(new):
            lines = (*(f"- {x}" for x in old[i:]), *(f"+ {x}" for x in new[j:]))
            return sum(map(len, lines)), 0, lines
        options = [((f"- {old[i]}",), 0, rest(i + 1, j)), ((f"+ {new[j]}",), 0, rest(i, j + 1))]
        start, end = _shared_ends(old[i], new[j])
        if old[i] != new[j] and (moved := old[i].lstrip(" ")) == new[j].lstrip(" "):  # A chat that drops the spaces would show no difference.
            options.insert(0, ((f"+ (moved {'right' if len(new[j]) > len(old[i]) else 'left'}) {moved}",), start + end, rest(i + 1, j + 1)))
        elif start + end > 3:
            a, b = _without_shared_ends(old[i], new[j], keep)
            options.insert(0, ((f"- {a}", f"+ {b}"), start + end, rest(i + 1, j + 1)))
        return min(((sum(map(len, lines)) + size, more - shared, (*lines, *after)) for lines, shared, (size, more, after) in options),
                   key=lambda option: option[:2])
    return list(rest(0, 0)[2])


def _shared_ends(old: str, new: str) -> tuple[int, int]:
    start = len(os.path.commonprefix([old, new]))
    return start, len(os.path.commonprefix([old[start:][::-1], new[start:][::-1]]))


def _without_shared_ends(old: str, new: str, keep: int) -> tuple[str, str]:
    """An old and a new line without most of what both start and end with. Whatever differs stays."""
    left, right = (max(0, n - keep) for n in _shared_ends(old, new))
    while left and re.fullmatch(r"\w\w", old[left - 1:left + 1]):  # Never cut a word in two.
        left -= 1
    while right and re.fullmatch(r"\w\w", old[len(old) - right - 1:len(old) - right + 1]):
        right -= 1
    left, right = (n if n > 3 else 0 for n in (left, right))
    a, b = ("..." * (left > 0) + x[left:len(x) - right] + "..." * (right > 0) for x in (old, new))
    return a, b


def edit_text(patch: dict, keep: int | None = None) -> str:
    return "\n".join([f"{patch['path']} ({patch['category']})", *changes(patch, keep)])


def edit_question(patch: dict, last: dict | None = None) -> str:
    """What a person reads before approving an edit: the error, if there is room for it, and always every change."""
    texts = [head + edit_text(patch, keep) for head in (reason_for(patch, last), "") for keep in (999, 60, 30, 15, 5)]
    return next((x for x in texts if len(as_code(x)) <= MAX_TEXT), texts[-1])


def reason_for(edit: dict, last: dict | None) -> str:
    """The error that an edit is meant to fix. Without it, a person can only guess whether the edit makes sense."""
    crash = [frame for frame in (last or {}).get("frames", []) if frame["path"]][-1:]
    if not crash or not last["errors"]:
        return ""
    path, line, code = (crash[0][k] for k in ("path", "line", "code"))
    hit = path == edit["path"] and any(x.startswith("- ") and code in x for x in changes(edit))
    return f"{' '.join(last['errors'][-1].split())} ({path} line {line}{'' if hit else ', which this edit does not change'})\n"


def as_code(text: str) -> str:
    """For a chat that knows Markdown. Telegram would show "- old" and "+ new" as the same bullet.

    OpenClaw writes "Description: " in front, and a block must start on a new line, so there is a line before it.
    No text can end the block early, because its fence is longer than any row of backticks in the text.
    """
    fence = "`" * max(3, 1 + max(map(len, re.findall("`+", text)), default=0))
    return f"see below\n{fence}diff\n{text}\n{fence}"


def check_claim(claim: dict) -> list[str]:
    missing = REQUIRED - claim.keys()
    if missing:
        return [f"missing: {', '.join(sorted(missing))}"]
    problems = []
    if not re.fullmatch(r"[a-z0-9][a-z0-9-]{0,40}", claim["id"]):
        problems.append("id must be short, lower case, with only letters, digits and dashes")
    if not re.fullmatch(r"https://github\.com/[\w.-]+/[\w.-]+", claim["repo"]):
        problems.append("repo must be a public GitHub URL")
    if not re.fullmatch(r"[0-9a-f]{40}", claim["commit"]):
        problems.append("commit must be a full 40-character hash")
    try:
        if Decimal(claim["tolerance"]) < 0 or not Decimal(claim["value"]).is_finite():
            problems.append("value or tolerance is out of range")
    except (InvalidOperation, TypeError):
        problems.append("value and tolerance must be numbers written as strings")
    try:
        if re.compile(claim["metric"]["pattern"]).groups != 1:
            problems.append("the metric pattern needs exactly one group")
    except (re.error, KeyError, TypeError) as err:
        problems.append(f"bad metric pattern: {err}")
    if claim["runs"] < 1 or (claim["deterministic"] and claim["runs"] < 2):
        problems.append("a deterministic evaluation needs at least 2 runs")
    if not claim["deterministic"] and "{seed}" not in claim["command"] and not claim.get("unseeded"):
        problems.append("a seeded evaluation needs {seed} in its command")
    for item in claim.get("downloads", []):
        if not (re.fullmatch(r"https://\S+", item["url"]) and re.fullmatch(r"[0-9a-f]{64}", item["sha256"]) and item["path"]):
            problems.append("a download needs an https address, a SHA-256 and a path")
    if re.search(rf"(?<![\d.]){re.escape(str(claim['value']))}(?!\d|\.\d)", claim["command"] + json.dumps(claim["metric"])):
        problems.append("the claimed number appears in the command or the metric")
    return problems


class Case:
    def __init__(self, folder: Path):
        self.folder, self.sealed, self.notes = folder, folder / "sealed", folder / "case"

    @staticmethod
    def home() -> Path:
        return Path(os.environ.get("REPRO_HOME") or Path.home() / ".paper-reproducer")

    @classmethod
    def create(cls, claim: dict, mode: str, home: Path | None = None) -> Case:
        problems = check_claim(claim)
        if problems:
            raise ValueError("; ".join(problems))
        case = cls._new(claim["id"], mode, home)
        case.freeze({**claim, "mode": mode})
        return case

    @classmethod
    def draft(cls, known: dict, mode: str, home: Path | None = None) -> Case:
        """A case for an unknown paper. Its claim is still to be found, and then confirmed by a person."""
        case = cls._new(known["id"], mode, home)
        case.set_draft({**known, "mode": mode})
        return case

    @classmethod
    def _new(cls, name: str, mode: str, home: Path | None) -> Case:
        if mode not in ("step", "auto"):
            raise ValueError("mode must be step or auto")
        folder = (home or cls.home()) / "runs" / f"{name}-{mode}-{time.strftime('%Y%m%d-%H%M%S')}"
        while folder.exists():  # Two in the same second.
            folder = folder.with_name(f"{folder.name}b")
        case = cls(folder)
        for folder in (case.sealed, case.notes, case.folder / "cache" / ".cache"):
            folder.mkdir(parents=True)
        case._write("patches", [])
        case._write("approvals", [])
        return case

    @classmethod
    def current(cls, home: Path | None = None) -> Case:
        """The case the agents work on. One GPU runs one case at a time."""
        pointer = (home or cls.home()) / "current"
        if not pointer.exists():
            raise RuntimeError("no case has been started")
        return cls((home or cls.home()) / "runs" / pointer.read_text(encoding="utf-8").strip())

    def make_current(self) -> None:
        (self.folder.parent.parent / "current").write_text(self.folder.name, encoding="utf-8")

    @contextmanager
    def busy(self):
        """One step at a time, or a fix could change the case while an attempt is running."""
        with (self.folder / "lock").open("w") as lock:
            if fcntl:
                try:
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    raise RuntimeError("another step of this case is still running; wait for it") from None
            yield

    def is_busy(self) -> bool:
        """Whether a step is running right now, in this conversation or another one."""
        try:
            with self.busy():
                return False
        except RuntimeError:
            return True

    def wait(self, seconds: float = 3600) -> None:
        """Until a step that is running somewhere else is over."""
        end = time.monotonic() + seconds
        while self.is_busy() and time.monotonic() < end:
            time.sleep(1)

    def _maybe(self, name: str):
        return self._read(name) if (self.sealed / f"{name}.json").exists() else None

    def _read(self, name: str):
        return json.loads((self.sealed / f"{name}.json").read_text(encoding="utf-8"))

    def _write(self, name: str, value) -> None:
        target = self.sealed / f"{name}.json"
        temporary = target.with_suffix(".tmp")
        temporary.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
        temporary.replace(target)

    def is_frozen(self) -> bool:
        return (self.sealed / "seal.json").exists()

    def freeze(self, claim: dict) -> None:
        if self.is_frozen():
            raise RuntimeError("the claim is already frozen")
        self._write("claim", claim)
        self._write("seal", {"claim_sha256": digest(self._read("claim"))})

    def set_draft(self, known: dict) -> None:
        self._write("draft", known)

    def wanted(self) -> str:
        """What the user asked to check, if they said it when they sent the link."""
        return (self._maybe("draft") or {}).get("wanted", "")

    def proposal(self) -> dict | None:
        """The claim an agent found. It counts for nothing until a person has confirmed it."""
        return self._maybe("proposal")

    def propose(self, claim: dict) -> None:
        self._write("proposal", {**claim, "mode": self._read("draft")["mode"]})

    def paper_text(self) -> str:
        file = self.folder / "paper.txt"
        return file.read_text(encoding="utf-8") if file.exists() else ""

    def claim(self) -> dict:
        """The frozen claim. Before that, what is known of the paper: at least its repo, commit and mode."""
        if not self.is_frozen():
            return self._read("draft")
        claim = self._read("claim")
        if digest(claim) != self._read("seal")["claim_sha256"]:
            raise RuntimeError("the claim changed after it was frozen")
        return claim

    def environment(self) -> dict | None:
        return self._maybe("environment")

    def set_environment(self, spec: dict) -> None:
        self._write("environment", spec)

    def patches(self) -> list[dict]:
        """Recorded edits. Each one must still be allowed or approved for its exact text."""
        approved = set(self._read("approvals"))
        patches = self._read("patches")
        for patch in patches:
            if patch["action"] != "allow" and self.patch_hash(patch) not in approved:
                raise RuntimeError(f"the edit to {patch['path']} has no approval")
        return patches

    @staticmethod
    def patch_hash(patch: dict) -> str:
        return digest([patch["path"], patch["old"], patch["new"]])

    def add_patch(self, patch: dict) -> None:
        self._write("patches", [*self._read("patches"), patch])

    def pending_edit(self) -> dict | None:
        """An edit that runs only if a person approves the next attempt."""
        return self._maybe("pending")

    def set_pending(self, patch: dict | None) -> None:
        self._write("pending", patch)

    def approve(self, approved_hash: str) -> None:
        self._write("approvals", [*self._read("approvals"), approved_hash])

    def is_approved(self, approved_hash: str) -> bool:
        return approved_hash in self._read("approvals")

    def warn(self, reasons: list[str]) -> None:
        """What pre-flight wants a person to know before the first attempt."""
        self._write("preflight", reasons)

    def set_unasked(self) -> None:
        self._write("unasked", True)

    def was_unasked(self) -> bool:
        """Whether an approval question reached nobody. True only once, so the next try goes ahead."""
        if not self._maybe("unasked"):
            return False
        self._write("unasked", False)
        return True

    def was_turned_down(self) -> bool:
        """Whether a person has just refused an edit, and nothing new was proposed since."""
        latest = next((e for e in reversed(self.events()) if e["event"] in ("decision", "edit proposed", "environment", "attempt")), {})
        return latest.get("decision") == "deny" and latest["edit"] is not None

    def first_time(self, problem: str, details: list[str]) -> bool:
        """Whether to raise a problem now. The same one is only raised once."""
        if not details or self._maybe("raised") == [problem, details]:
            return False
        self._write("raised", [problem, details])
        return True

    def last_attempt(self) -> dict | None:
        return self._maybe("last")

    def record_attempt(self, attempt: dict) -> None:
        self._write("last", attempt)

    def record_failure(self, state: str, what: str) -> None:
        self._write("failures", {**(self._maybe("failures") or {}), state: what})

    def failure(self, state: str) -> str | None:
        """How an earlier attempt with exactly this state failed."""
        return (self._maybe("failures") or {}).get(state)

    def state(self, environment: dict | None = None) -> str:
        """Everything an attempt depends on. It changes with every accepted fix."""
        spec = environment or self.environment() or {}
        same = {name: sorted(value) if isinstance(value, list) else value for name, value in spec.items()}
        return digest([same, self._read("patches"), self.pending_edit()])

    def gate(self, action: str) -> dict | None:
        """What a person must approve before `action` runs, or None in auto mode.

        The hash covers the exact state, so an approval cannot be used for anything else.
        """
        if action == "confirm":  # Asked in auto mode too: an agent must never choose what counts as success.
            found = self.proposal()
            if self.is_frozen() or not found:
                return None
            text = claims.question(found, MAX_TEXT - len(as_code("")))
            return {"title": "Is this the right claim to check?", "text": text, "shown": as_code(text), "edit": False, "hash": digest([action, found])}
        if not self.is_frozen():
            return None
        claim, last, edit = self.claim(), self.last_attempt(), self.pending_edit()
        if claim["mode"] == "auto":
            return None
        if action == "verify":
            title, text = "Run the final check", f"Offline, {claim['runs']} runs: {claims.run_line(claim)}"
        elif edit:
            title, text = "Edit the paper's code, then run it", edit_question(edit, last)
        else:
            title = f"Attempt {(last or {'number': 0})['number'] + 1}: {claim['id']}"
            spec = self.environment() or {}
            text = " ".join([f"Python {spec.get('python')}:", *spec.get("pip", []), *(f"{k}={v}" for k, v in spec.get("env", {}).items())])
            if last is None:
                text = "\n".join([*(self._maybe("preflight") or []), f"Command: {claims.run_line(claim)}", text])
        number = last["number"] if last else 0
        if len(as_code(text)) > MAX_TEXT:  # Never an edit: propose_edit does not let one through that is this long.
            text = text[:MAX_TEXT - 50] + " ..."
        return {"title": title[:MAX_TITLE], "text": text, "shown": as_code(text), "edit": action == "attempt" and edit is not None,
                "hash": digest([action, number, self.state(), claim])}

    def check_gate(self, action: str) -> None:
        gate = self.gate(action)
        if gate and not self.is_approved(gate["hash"]):
            raise RuntimeError(f"needs a person's approval: {gate['title']} ({gate['hash']})")

    def result(self) -> dict | None:
        return self._maybe("run")

    def check_open(self) -> None:
        """A verdict is final. Trying again means opening a new case."""
        if result := self.result():
            raise RuntimeError(f"this case is closed: {result['verdict']}. Nothing can change it, so stop here")

    def close(self, judged: dict, **details) -> dict:
        """Write the verdict with everything it rests on."""
        last = self.last_attempt() or {"number": 0, "total_seconds": 0}
        self._write("run", {**judged, "claim": self.claim(), "environment": self.environment(), "patches": self._read("patches"),
                            "attempts": last["number"], "attempt_seconds": last["total_seconds"], **details})
        self.log("verdict", verdict=judged["verdict"], reason=judged["reason"])
        return judged

    def events(self) -> list[dict]:
        return [json.loads(line) for line in (self.notes / "attempts.jsonl").read_text(encoding="utf-8").splitlines()]

    def log(self, event: str, **details) -> None:
        line = {"time": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "event": event, **details}
        with (self.notes / "attempts.jsonl").open("a", encoding="utf-8") as out:
            out.write(json.dumps(line) + "\n")
