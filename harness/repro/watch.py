"""Show what the current case is doing, in a second terminal. It only reads, so it can stay open."""

from __future__ import annotations

import re
import shutil
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from . import report, tools
from .case import Case

NOW = {
    "scout": "The scout is looking for a result to check",
    "confirm": "The chat asks whether this is the right claim",
    "reader": "The reader is choosing the packages",
    "attempt": "Next: a run of the paper's code",
    "fixer": "The fixer is looking for the cause",
    "verify": "Next: the check, offline and from a clean checkout",
    "report": "The reporter is writing the report",
}


def _last_line(log: Path) -> str:
    """What the code printed last. Its control characters are left out, because they could change this terminal."""
    with log.open("rb") as file:
        file.seek(max(0, log.stat().st_size - 4000))
        text = re.sub(r"\x1b\[[0-9;?]*[A-Za-z]", "", file.read().decode("utf-8", errors="replace"))
    lines = [re.sub(r"[^\x20-\x7e\xa0-\uffff]", "", line).strip() for line in re.split(r"[\r\n]+", text)]
    return next((line for line in reversed(lines) if line), "nothing printed yet")


def _running(case: Case, events: list[dict]) -> Path | None:
    """The log of the run that is going on. The case's lock would say so too, but testing it could get in the way of the next step."""
    if case.result() or events[-1]["event"] == "interrupted":
        return None
    over = {f"attempt-{event['number']}" for event in events if event["event"] == "attempt"}
    logs = [log for log in (case.notes / "logs").glob("*.txt") if log.stem.removesuffix("-build") not in over]
    return max(logs, key=lambda log: log.stat().st_mtime, default=None)


def look(case: Case) -> tuple[list[str], str]:
    """The steps so far, and what is going on now."""
    events, happened = case.events(), report.steps(case, with_verdict=True)
    if not (log := _running(case, events)):
        return happened, NOW.get(tools.next_step(case), "Finished. Waiting for the next paper")
    # Nothing is written to the case while a run goes on, so the last entry is about as old as the run.
    seconds = int((datetime.now(timezone.utc) - datetime.strptime(events[-1]["time"], "%Y-%m-%dT%H:%M:%S%z")).total_seconds())
    kind, number, *build = log.stem.split("-")
    run = f"Attempt {number}" if kind == "attempt" else f"Check run {number}"
    return happened, f"{run}{', building its container' if build else ''}, {report.duration(seconds)}: {_last_line(log)}"


def watch(out=sys.stdout, sleep=time.sleep) -> None:
    name, shown = None, 0
    while True:
        width = shutil.get_terminal_size().columns - 1
        try:
            case = Case.current()
            happened, now = look(case)
        except RuntimeError:
            happened, now = [], "No paper has been started yet"
        except (ValueError, IndexError, FileNotFoundError):  # Read while the harness was writing.
            sleep(1)
            continue
        else:
            if case.folder.name != name:
                name, shown = case.folder.name, 0
                out.write(f"\r\033[K\n{name}\n")
        out.writelines(f"\r\033[K{number:2}. {step}\n" for number, step in enumerate(happened[shown:], shown + 1))
        shown = max(shown, len(happened))
        out.write(f"\r\033[K{now[:width]}")
        out.flush()
        sleep(1)
