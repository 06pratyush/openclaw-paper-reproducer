"""Decide whether a proposed source edit may run without a person's approval.

Everything is gated unless it is proven to change nothing but where a name is imported from.
"""

from __future__ import annotations

import ast
import difflib
import re
import warnings
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path, PurePosixPath


@dataclass(frozen=True)
class Verdict:
    action: str  # "allow", "gate" or "refuse"
    category: str
    reason: str


MARKER = "import group"


class _Imports(ast.NodeTransformer):
    """Replace each run of import statements with a marker, and note what every run binds."""

    def __init__(self):
        self.groups: list[dict[str, tuple[str, str]]] = []

    def generic_visit(self, node):
        super().generic_visit(node)
        for name, value in ast.iter_fields(node):
            if isinstance(value, list) and any(isinstance(v, (ast.Import, ast.ImportFrom)) for v in value):
                setattr(node, name, self._collapse(value))
        return node

    def _collapse(self, statements: list) -> list:
        kept, group = [], None
        for item in statements:
            if not isinstance(item, (ast.Import, ast.ImportFrom)):
                kept.append(item)
                group = None
                continue
            if group is None:
                group = {}
                self.groups.append(group)
                kept.append(ast.Expr(ast.Constant((MARKER,))))
            for a in item.names:
                if isinstance(item, ast.Import):
                    group[a.asname or a.name] = ("", a.name)
                else:
                    group[a.asname or a.name] = (a.name, "." * item.level + (item.module or ""))
        return kept


def import_only(before: str, after: str, repo_modules: set[str]) -> bool:
    """True when the only change is the module that some names are imported from.

    Every group must still bind the same names to the same attributes, in the same place.
    Otherwise an import could replace a function the evaluation uses.
    """
    try:
        old_tree, new_tree = ast.parse(before), ast.parse(after)
    except (SyntaxError, ValueError):
        return False
    old, new = _Imports(), _Imports()
    if ast.dump(old.visit(old_tree)) != ast.dump(new.visit(new_tree)):
        return False
    for was, now in zip(old.groups, new.groups, strict=True):
        if was.keys() != now.keys():
            return False
        for name, (attribute, module) in now.items():
            if attribute != was[name][0]:
                return False
            if module != was[name][1] and (module.startswith(".") or module.split(".")[0] in repo_modules):
                return False
    return True


def resolve(repo: Path, relative: str) -> Path:
    """A path inside the repo, or ValueError."""
    pure = PurePosixPath(relative.replace("\\", "/"))
    if pure.is_absolute() or ":" in relative or ".." in pure.parts or ".git" in {p.lower() for p in pure.parts}:
        raise ValueError(f"path not allowed: {relative}")
    target = (repo / pure).resolve()
    if not target.is_relative_to(repo.resolve()):
        raise ValueError(f"path leaves the repo: {relative}")
    return target


def apply(text: str, old: str, new: str) -> str:
    if not old:
        raise ValueError("old text is empty")
    if text.count(old) != 1:
        raise ValueError(f"old text must match exactly once, found {text.count(old)}")
    return text.replace(old, new)


def _squeeze(text: str) -> str:
    return "".join(text.split())


def _left_out(text: str, old: str) -> list[str]:
    """The lines of the file that old skips, if everything else in it stands there in the same order."""
    places = [i for i, c in enumerate(text) if not c.isspace()]
    whole, parts = _squeeze(text), [_squeeze(line) for line in old.splitlines() if line.strip()]
    best, start = [], whole.find(parts[0])
    while start >= 0:
        found, at = [], start
        for part in parts:
            if (at := whole.find(part, at)) < 0:
                break
            found.append((at, at := at + len(part)))
        if len(found) == len(parts) and (not best or found[-1][1] - start < best[-1][1] - best[0][0]):
            best = found
        start = whole.find(parts[0], start + 1)
    gaps = [text[places[end]:places[begin - 1] + 1] for (_, end), (begin, _) in zip(best, best[1:], strict=False) if begin > end]
    return [line.strip() for gap in gaps for line in gap.splitlines() if line.strip()]


def find(text: str, old: str) -> str:
    """The file's own text that old means, or ValueError with what is wrong with old.

    Small models join and re-indent lines when they copy them, so white space does not count for finding
    the place. Only the text returned here is judged, shown to a person and replaced.
    """
    if not old.strip():
        raise ValueError("old text is empty")
    count = text.count(old)
    if count == 0:
        pattern = r"\s*".join(re.escape(c) for c in _squeeze(old))
        # Take in the real indentation and line end if old had them, because new has them too.
        found = re.findall((r"[ \t]*" if old[0] in " \t" else "") + pattern + (r"[ \t]*\n" if old[-1] == "\n" else ""), text)
        count, old = len(found), found[0] if found else old
    if count == 1:
        return old
    if count > 1:
        raise ValueError(f"old text appears {count} times in the file. Add a line before or after it")
    lines = [line.strip() for line in text.splitlines()]
    for line in filter(None, map(str.strip, old.splitlines())):
        if _squeeze(line) not in _squeeze(text):
            near = difflib.get_close_matches(line, lines, 1)
            hint = f". Line {lines.index(near[0]) + 1} of the file is: {near[0][:160]}" if near else ""
            raise ValueError(f"old text has a line that is not in the file: {line[:160]}{hint}")
    if 0 < len(left_out := _left_out(text, old)) <= 5:
        raise ValueError(f"old text leaves out {'this line' if len(left_out) == 1 else 'these lines'} of the file: {' | '.join(left_out)[:400]}. "
                         "Put it into old and into new as well, at the same place")
    raise ValueError("the lines of old text do not follow each other in the file. Replace fewer lines")


def _reindent(text: str, given: str, real: str, new: str) -> str:
    """Move new to the right by as much as the model moved old to the left when it copied it from the file."""
    start = text.index(real)
    before = text[text.rfind("\n", 0, start) + 1:start]
    if before.strip():  # The edit starts in the middle of a line.
        return new

    def indent(line: str) -> int:
        return len(line) - len(line.lstrip(" "))

    in_file = {line.strip(): indent(line) for line in (before + real).splitlines()}
    copied = [line for line in given.splitlines() if line.strip() in in_file and line.strip()]
    moved = {in_file[line.strip()] - indent(line) for line in copied}
    if len(moved) != 1 or (by := moved.pop()) <= 0:
        return new
    if len(copied) == 1 and all(indent(line) >= by for line in new.splitlines()[1:] if line.strip()):
        # Maybe only the first line lost its indentation. If the file is fine with new as it is, it did.
        if not _parses(text.replace(real, new)) or _parses(text):
            return new
    lines = [" " * by + line if line.strip() else line for line in new.splitlines(keepends=True)]
    return "".join(lines).removeprefix(before)  # What stands before the edit stays in the file.


def whole_lines(text: str, old: str, new: str) -> tuple[str, str]:
    """The same edit, written as whole lines, so that comparing the two shows everything it does."""
    given, old = old, find(text, old)
    start = text.index(old)
    new = _reindent(text, given, old, new)
    end = start + len(old)
    first, last = text.rfind("\n", 0, start) + 1, text.find("\n", end)
    last = len(text) if last < 0 else last
    return text[first:last], text[first:start] + new + text[end:last]


def statement(text: str, line: int) -> range:
    """All lines of the statement that this line is in. When a call goes on over several lines, an error names only the first of them."""
    found = range(line, line + 1)
    try:
        with warnings.catch_warnings(action="ignore"):
            tree = ast.parse(text)
    except (SyntaxError, ValueError):
        return found
    for node in ast.walk(tree):  # From the outside in, so the smallest statement comes last.
        if isinstance(node, ast.stmt):
            inside = getattr(node, "body", None)
            last = max(node.lineno, inside[0].lineno - 1) if inside else node.end_lineno
            if node.lineno <= line <= last:
                found = range(node.lineno, last + 1)
    return found


def left_out(text: str, line: int, old: str, new: str) -> list[str]:
    """The arguments of the calls in this statement that an edit removes. Without one, the code runs, but computes something else."""
    lines, bare = statement(text, line), ["".join(part.split()) for part in (old, new)]
    try:
        with warnings.catch_warnings(action="ignore"):
            calls = [node for node in ast.walk(ast.parse(text)) if isinstance(node, ast.Call) and node.lineno in lines]
    except (SyntaxError, ValueError):
        return []
    said = [ast.get_source_segment(text, value) or "" for call in calls for value in [*call.args, *(keyword.value for keyword in call.keywords)]]
    return list(dict.fromkeys(part for part in said if (short := "".join(part.split())) and short in bare[0] and short not in bare[1]))


def touches(old: str, new: str, first: int, lines: range) -> bool:
    """Whether an edit changes something in these lines. Its old text starts at line `first`, and most of it can stay the same."""
    steps = difflib.SequenceMatcher(None, old.splitlines(), new.splitlines(), autojunk=False).get_opcodes()
    return any(first + start in lines[1:] if kind == "insert" else not set(range(first + start, first + end)).isdisjoint(lines)
               for kind, start, end, *_ in steps if kind != "equal")


def _parses(text: str) -> str | None:
    """None, or the syntax error."""
    try:
        ast.parse(text)
    except (SyntaxError, ValueError) as err:
        return str(err)
    return None


def _forms(claimed: str) -> list[str]:
    """The claimed number, and for a percentage the same as a share, because much code prints 0.832 for 83.2."""
    number = Decimal(claimed)
    share = format(number.scaleb(-2).normalize(), "f")
    return [claimed] + [share] * (1 < abs(number) <= 100 and len(number.normalize().as_tuple().digits) > 2)  # 0.81 is too common in other code.


def judge_edit(repo: Path, relative: str, old: str, new: str, claimed: str, eval_files: set[str]) -> Verdict:
    try:
        target = resolve(repo, relative)
        if not target.is_file():
            return Verdict("refuse", "invalid", f"no such file in the repo: {relative}")
        before = target.read_text(encoding="utf-8")
        after = apply(before, old, new)
    except (ValueError, OSError) as err:
        return Verdict("refuse", "invalid", str(err))
    if not all(c.isprintable() or c in "\n\t" for c in new):
        return Verdict("refuse", "invalid", "the edit contains hidden characters")
    if written := next((number for number in _forms(claimed) if number in new and number not in old), None):
        return Verdict("refuse", "target", f"the edit contains the claimed number {written}")
    if target.suffix == ".py" and not _parses(before) and (broken := _parses(after)):
        return Verdict("refuse", "invalid", f"the file would no longer be valid Python: {broken}. Check the indentation of new")
    modules = {p.stem for p in repo.rglob("*.py")} | {p.parent.name for p in repo.rglob("__init__.py")}
    if target.suffix == ".py" and import_only(before, after, modules):
        return Verdict("allow", "import", "only the module a name is imported from changed")
    path = target.relative_to(repo.resolve()).as_posix()
    if path in eval_files:
        return Verdict("gate", "evaluation", f"{path} runs the evaluation")
    return Verdict("gate", "source", f"{path} may affect the result")
