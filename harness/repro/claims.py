"""Turn the link to any paper's code into a claim that can be checked.

An agent chooses the command, the number and the words printed before it. Nothing it says is taken on
trust: the number must stand in the repo, in the paper or in the user's own message, and the words must
stand in the code that the command runs. A person then confirms the claim before it is frozen.
"""

from __future__ import annotations

import ast
import html
import http.client
import itertools
import json
import os
import posixpath
import re
import shlex
import subprocess
import urllib.request
import warnings
from decimal import Decimal, InvalidOperation
from html.parser import HTMLParser
from pathlib import Path

from . import imports

GITHUB = re.compile(r"github\.com/([\w.-]+)/([\w.-]+)", re.I)
# Any link, or the number of a paper: the digits in it are not a result that somebody wants checked.
LINK = re.compile(r"\S*(?:://|github\.com/|arxiv\.org/|alphaxiv\.org/|huggingface\.co/|doi\.org/)\S*|\barxiv[:.]\s*\S+|(?<![\d.])\d{4}\.\d{4,5}(?:v\d+)?(?![\d.]*\d)", re.I)
ARXIV = re.compile(r"(?:(?:arxiv|alphaxiv)\.org/\w+/|huggingface\.co/papers/|arxiv[:.]\s*|^\s*)(\d{4}\.\d{4,5})", re.I)  # The last one is a DOI.
SPLIT = " \x1f "
OTHERS = re.compile(r"\b(buil[dt]s?|based) (up)?on\b|\binspired by\b|\bextend(s|ing)?\b|\bthank|\bborrow|\bfork(ed)? (of|from)\b|\bcompared? (to|with)\b", re.I)
OWN_PAPER = re.compile(r"\b(?:our|this|the|original) \[?(?:\w+ )?\[?paper\W{0,4}(?:(?:at|on|in|here)\W{1,3})?(?:https?://)?(?:www\.)?arxiv\.org/(?:abs|pdf|html)/(\d{4}\.\d{4,5})", re.I)
VALIDATION = re.compile(r"(?<![a-z])(val|valid|validation|dev)(?![a-z])", re.I)
HOLE = re.compile(r"\{[^{}]*\}|%[-\d.]*[a-zA-Z]")  # Where a text gets a value filled in.
PAPER = "PAPER.txt"  # The paper's own text, which agents can read like a file of the repo.


def limit(minutes: str) -> int:
    """How many seconds one run of an unknown paper may take. Three runs of an hour are the most that fit into one turn of the lead."""
    return 60 * max(1, min(60, int(minutes))) if re.fullmatch(r"\d{1,4}", minutes, re.A) else 1800


RUN_SECONDS = limit(os.environ.get("REPRO_RUN_MINUTES", ""))
MAX_COMMAND, MAX_LABEL = 270, 50
WHICH = re.compile(r"data|task|corpus|env|model|arch|method|algo|^net", re.I)  # Options that say which experiment runs,
LENGTH = re.compile(r"epoch|iter|steps?$", re.I)  # and for how long.
ASIDE = re.compile(r"dir|path|root|file|folder|save|log|warm|eval|every|print|start|decay|parallel|version", re.I)
SCORE = r"acc(?!ord|ount|ess|ept|eler|umul|omp|omm|urate|us)|f1|auc|roc|\bap\b|precision|recall|prec@|top-?[15]\b|error|bleu|rouge|\bmap\b|dice|ndcg|spearman|pearson"
SCORE += r"|(?<![a-z])(?:wer|cer|m?iou|mrr|hits?@\d*|hr@\d*)(?![a-z])"
RESULT = re.compile(SCORE + r"|test|loss|score|result|rmse|\bmae\b|\bmse\b|perplexity|ppl|psnr|ssim|reward|(?<!geo)metric|elbo|likelihood|(?<![a-z])(?:fid|nll|bp[dc])(?![a-z])", re.I)
NUMBER = r"(?<![\w.,-])-?\d+(?:\.\d+)?(?![\w]|\.\d|,\d)"
RUNS = re.compile(r"(?:^|[\s`$>;&(])((?:[A-Z][A-Z0-9_]*=\S+\s+)*(?:cd\s+\S+\s*(?:&&|;)\s*)?(?:python[\d.]*|bash|sh)\s+[^`]*)")


def fetch(url: str) -> str:
    request = urllib.request.Request(url, headers={"User-Agent": "paper-reproducer"})
    try:
        with urllib.request.urlopen(request, timeout=30) as reply:
            return reply.read(8 * 2**20).decode("utf-8", errors="replace")
    except http.client.HTTPException as err:  # The connection broke off in the middle.
        raise ConnectionError(f"{url}: {err}") from err


class _Text(HTMLParser):
    """The words of a web page. Each table row becomes one line, and a merged cell is repeated, so that columns line up."""

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.parts, self.skip, self.cell, self.column, self.open = [], 0, None, 0, {}

    def handle_starttag(self, tag, attrs):
        self.skip += tag in ("script", "style", "annotation", "annotation-xml", "nav", "button")
        if tag in ("td", "th"):
            self._end_cell()
            self._merged_from_above()
            across, down = (min(int(n), 60) if (n := dict(attrs).get(name) or "1").isdigit() else 1 for name in ("colspan", "rowspan"))
            self.cell = (len(self.parts), max(1, across), down)
        elif tag in ("p", "tr", "h1", "h2", "h3", "h4", "li", "figcaption", "div", "br", "table"):
            self.parts.append("\n")
            self.column = 0
            if tag == "table":
                self.open = {}
        if tag == "a" and GITHUB.search(url := dict(attrs).get("href") or "") and not self.skip:
            self.parts.append(f" {url} ")  # Often only the words "our code" are visible.

    def handle_endtag(self, tag):
        self.skip = max(0, self.skip - (tag in ("script", "style", "annotation", "annotation-xml", "nav", "button")))
        if tag in ("td", "th"):
            self._end_cell()
        elif tag == "tr":
            self._end_cell()
            self._merged_from_above()

    def handle_data(self, data):
        if not self.skip:
            self.parts.append(" ".join(data.split("\n")))

    def _end_cell(self):
        if self.cell:
            (start, across, down), self.cell = self.cell, None
            text = " ".join("".join(self.parts[start:]).split())
            self.parts[start:] = [f"{text} | " * across]
            for _ in range(across):
                self.open[self.column] = (down - 1, text)
                self.column += 1

    def _merged_from_above(self):
        while (above := self.open.get(self.column, (0, "")))[0] > 0:
            self.parts.append(f"{above[1]} | ")
            self.open[self.column] = (above[0] - 1, above[1])
            self.column += 1


def plain(page: str) -> str:
    reader = _Text()
    reader.feed(page)
    lines = (" ".join(line.split()) for line in "".join(reader.parts).split("\n"))
    return "\n".join(line for line in lines if line.strip(" |"))


def paper(number: str, ask=fetch) -> dict:
    """Title and text of a paper on arXiv. The text can be missing, because a claim can do without."""
    found = {"paper": f"https://arxiv.org/abs/{number}", "title": "", "summary": "", "text": ""}
    try:
        page = ask(found["paper"])
        if got := re.search(r'<meta name="citation_title" content="(.*?)"\s*/?>', page, re.S):
            found["title"] = " ".join(html.unescape(got[1]).split())
        for name, start, end in (("summary", '<blockquote class="abstract', "</blockquote>"), ("comment", '<td class="tablecell comments', "</td>")):
            if got := re.search(rf"{start}[^>]*>(.*?){end}", page, re.S):
                found[name] = plain(got[1])
    except OSError:
        pass
    if not found["title"]:  # arXiv's service for programs has the same, but can take half a minute.
        try:
            entry = ask(f"https://export.arxiv.org/api/query?id_list={number}").partition("<entry>")[2]
            for name, tag in (("title", "title"), ("summary", "summary"), ("comment", "arxiv:comment")):
                if got := re.search(rf"<{tag}\b[^>]*>(.*?)</{tag}>", entry, re.S):
                    found[name] = " ".join(html.unescape(got[1]).split())
        except OSError as err:
            raise ConnectionError("arXiv did not answer") from err
    for site in ("https://arxiv.org/html/", "https://ar5iv.labs.arxiv.org/html/"):
        try:
            text = plain(ask(site + number))
        except OSError:
            continue
        if len(text) > 5000:  # Shorter pages only say that there is no such version.
            found["text"] = text
            break
    return found


def link(text: str) -> str | None:
    """The first GitHub repo that a text names."""
    if not (found := GITHUB.search(text)):
        return None
    return f"https://github.com/{found[1]}/{re.sub(r'([.]git)?[.]*$', '', found[2])}"


def own_repo(text: str) -> str | None:
    """The GitHub link that a paper gives for its own code, rather than for something that it compares with."""
    found = [m for m in GITHUB.finditer(text) if m[1].lower() not in ("arxiv", "brucemiller")]  # Links of the web page itself.
    own = [m for m in found if re.search(r"\b(our|code|source|implementation|release\w*|available|reproduc\w*)\b", text[max(0, m.start() - 160):m.start()], re.I)]
    return link((own or found)[0][0]) if found else None


def head(repo: str) -> str:
    """The commit that the repo stands at now. Everything later uses exactly this one."""
    # No password prompt and no saved login: a private repo is simply not found.
    done = subprocess.run(["git", "-c", "credential.helper=", "ls-remote", repo, "HEAD"], capture_output=True, text=True, timeout=60,
                          stdin=subprocess.DEVNULL, env={**os.environ, "GIT_TERMINAL_PROMPT": "0"})
    if done.returncode or not re.match(r"[0-9a-f]{40}\s", done.stdout):
        raise ValueError(f"there is no public repo at {repo}. Ask the user for the right GitHub link")
    return done.stdout[:40]


def draft(source: str, wanted: str = "", ask=fetch, find_head=head) -> tuple[dict, str]:
    """What is known before an agent has looked: repo, commit and paper. Also returns the paper's text."""
    number, repo, about = ARXIV.search(source), link(source), None
    if number:
        try:
            about = paper(number[1], ask)
        except ConnectionError as err:
            raise ValueError(f"{err}. Ask the user to try again in a few minutes") from err
        repo = repo or own_repo(" ".join((about.get("comment", ""), about["summary"], about["text"])))
        if repo is None:
            raise ValueError(f"{about['paper']} names no GitHub repo. Ask the user for the link to the paper's code")
    if repo is None:
        raise ValueError(f"{source[:80]!r} is neither a known paper nor a link. Ask the user for the GitHub link of the paper's code. Do not guess it")
    about = about or {"paper": repo, "title": "", "text": ""}
    name = re.sub(r"[^a-z0-9]+", "-", repo.rsplit("/", 1)[1].lower()).strip("-")[:40].strip("-") or "paper"
    return ({"id": name, "open": True, "repo": repo, "commit": find_head(repo), "paper": about["paper"], "title": about["title"],
             "wanted": " ".join(wanted.split())[:300]}, about["text"])


def paper_of(repo: Path, ask=fetch) -> dict | None:
    """The arXiv paper that the README is about. A README also links papers it only builds on, so the title has to fit its first lines, or it says "our paper"."""
    for file in readmes(repo)[:1]:
        text = _read(file)
        lines = [line for line in text.splitlines() if line.strip()]
        opening = re.split(r"(?<=[a-z)])[.;]\s", " ".join(lines[:3])) + [line for line in lines if re.match(r"##?\s", line)][:6]
        start = _phrase(" ".join(part for part in opening if not OTHERS.search(part)))
        for number in list(dict.fromkeys(re.findall(r"arxiv\.org/(?:abs|pdf|html)/(\d{4}\.\d{4,5})", text, re.I)))[:3]:
            about = paper(number, ask)
            names = [_phrase(part) for part in (about["title"], about["title"].partition(":")[0])]
            if any(len(name) >= 6 and name in start for name in names):
                return about
        whole = " ".join(text.split())
        for own in OWN_PAPER.finditer(whole):
            if not OTHERS.search(re.split(r"[.!?] ", whole[max(0, own.start() - 150):own.start()])[-1]):
                return paper(own[1], ask)
    return None


def _phrase(text: str) -> str:
    """Without what a README and a title often write differently: spaces, dashes, capitals and a plural s."""
    return "".join(re.sub(r"s$", "", word) for word in re.findall(r"[a-z0-9]+", text.lower()))


# What the agent chooses from -----------------------------------------------------------------------

def _read(file: Path) -> str:
    return file.read_text(encoding="utf-8", errors="replace")


def readmes(repo: Path) -> list[Path]:
    """Files that explain the repo, the main one first."""
    files = [p for p in repo.rglob("*") if p.suffix.lower() in (".md", ".rst", ".txt", "") and p.is_file()
             and re.match(r"readme|results?|reproduc|experiments?|usage|model_?zoo", p.name, re.I)]
    return sorted(files, key=lambda p: (len(p.relative_to(repo).parts), not p.name.lower().startswith("readme"), p.as_posix()))[:8]


def _whole_lines(text: str) -> list[tuple[int, str]]:
    """Numbered lines. A command that goes on with a backslash becomes one line."""
    found, goes_on = [], False
    for number, line in enumerate(text.splitlines(), 1):
        part = line.rstrip().removesuffix("\\").strip()
        if goes_on:
            found[-1] = (found[-1][0], f"{found[-1][1]} {part}")
        else:
            found.append((number, part))
        goes_on = line.rstrip().endswith("\\")
    return found


def _lines(repo: Path) -> list[tuple[str, int, str, str]]:
    """File, line number, heading and text."""
    found = []
    for file in readmes(repo):
        heading = ""
        for number, line in _whole_lines(_read(file)):
            if title := re.match(r"#+\s+(.*)", line):
                heading = title[1].strip()[:60]
            found.append((file.relative_to(repo).as_posix(), number, heading, line))
    return found


def heading(repo: Path) -> str:
    """The first heading of the README, for a repo that does not say which paper it belongs to."""
    text = "".join(_read(file) for file in readmes(repo)[:1])
    found = re.search(r"^#[ \t]+(\S.*)$|^(\S.*)\r?\n=+[ \t]*$|<h1[^>]*>([\s\S]*?)</h1>", text, re.M)
    said = next(filter(None, found.groups())) if found else ""
    return " ".join(re.sub(r"!?\[([^\]]*)\]\([^)]*\)|<[^>]+>|[*`#]", r"\1", said).split())[:120]


def _experiments(repo: Path, command: str) -> list[tuple[str, str]]:
    """The commands in a shell script that has several. Run as a whole, it would print several results."""
    found, folder = {}, re.match(r"cd\s+\S+\s*(?:&&|;)\s*", command)
    for script in imports.scripts(repo, command):
        for number, line in _whole_lines(_read(script)):
            if not line.startswith("#") and (got := RUNS.search(line)) and "$" not in got[1]:
                run = re.sub(r"\s*(?:\d?>|\|\s*tee\b|&\s*$|\s#).*", "", " ".join(got[1].split()))  # Not into a log file.
                run = run if run.startswith("cd ") or not folder else folder[0] + run
                found.setdefault(run, f"{script.relative_to(repo).as_posix()} line {number}")
    return list(found.items())[:12] if len(found) > 1 else []


STARTS = r"__name__\s*==|ArgumentParser\(|^(?:for|while|with|print)\b"  # A file that does something when it is run.


def commands(repo: Path) -> list[str]:
    """What the README says to run, and then other files that can be started and print a result."""
    found = {}
    for file, number, heading, line in _lines(repo):
        if got := RUNS.search(line):
            # "python main --lr 0.1" is a common slip for main.py.
            command = re.sub(r"(python[\d.]*\s+)([\w/]+)(?=\s|$)", lambda m: m[0] + ".py" * (repo / f"{m[2]}.py").is_file(), " ".join(got[1].split()))
            if re.search(r"\.(py|sh|ipynb)\b|\s-m\s", command) and "setup.py" not in command:
                for run, place in _experiments(repo, command) or [(command, f"{file} line {number}" + (f", under {heading!r}" if heading else ""))]:
                    found.setdefault(run, place)
    named, room = set(re.findall(r"[\w-]+\.\w+\b", " ".join(found))), 30 if not found else 6 if len(found) < 8 else 0
    files = [p for p in repo.rglob("*.py") if p.name not in named and p.name != "setup.py" and not {"test", "tests"} & set(p.relative_to(repo).parts[:-1])]
    for file in sorted(files, key=lambda p: (len(p.relative_to(repo).parts), p.name))[:200 if room else 0]:
        run = f"python {file.relative_to(repo).as_posix()}"
        if room and re.search(STARTS, _read(file), re.M) and prints(repo, run):
            found[run] = "not in the README; runs with the default settings of the code"
            room -= 1
    if not named:
        for file in sorted(repo.rglob("*.ipynb")):
            found[f"jupyter execute {file.relative_to(repo).as_posix()}"] = "a notebook of the repo"
    if not found:  # Better than nothing. The person who is asked sees what it is.
        found = {f"python {p.relative_to(repo).as_posix()}": "not in the README; prints no result with a usual name" for p in sorted(files) if re.search(STARTS, _read(p), re.M)}
    return [f"{command}   ({place}{unsaid(repo, command)})" for command, place in itertools.islice(found.items(), 30)]


def unsaid(repo: Path, command: str) -> str:
    """The data and model that the code takes when the command names none. The scout has to pick the number that belongs to them."""
    chosen = ", ".join(f"{name} {value}" for name, value in defaults(repo, command).items() if not value.isdigit())
    return f"; default in the code: {chosen}"[:120] if chosen else ""


# What the user asked for ---------------------------------------------------------------------------

def own_words(said: str, wanted: str) -> str:
    """What the user wants checked, as they wrote it. An agent that passes it on can leave out half, such as the number."""
    mine, passed = (" ".join(LINK.sub(" it ", words).split()) for words in (said, wanted))
    return mine if re.search(r"\d|\.(?:py|sh|ipynb)\b", mine) else "" if passed == "it" else passed


def asked_mode(said: str, passed: str, before: str = "") -> str:
    """How much the user wants to decide is up to them, and not to the agent that passes it on. If they do not say, a paper keeps the mode it had."""
    words = said.lower()
    named = set(re.findall(r"(?<![\w/.-])(step|auto)[\s-]*mode\b", words))
    if len(named) == 1:
        return named.pop()
    # "Not in auto mode, take step mode", or only "auto", as in "auto encoder", is for the agent to understand.
    return passed if not words or re.search(r"(?<![\w/.-])(step|auto)\b", words) else before or "step"


def asked_command(repo: Path, wanted: str) -> str:
    """The command in the user's message, if it runs a file of the repo. The sentence can go on after it."""
    if not (got := RUNS.search(wanted)):
        return ""
    command = clean_command(re.split(r"[,.!?](?:\s|$)|\s(?:in (?:auto|step) mode|and|which|that|it|should|please|gives?|prints?)\b(?!=)", got[1])[0])
    return "" if _check_command(repo, command) else command


def asked_numbers(repo: Path, wanted: str) -> list[str]:
    """The numbers in the user's message that can be results. The settings in a command are none."""
    rest = " ".join(wanted.split()).replace(asked_command(repo, wanted) or "\0", " ")
    numbers = list(dict.fromkeys(re.findall(NUMBER, rest)))
    return ([n for n in numbers if "." in n or re.search(rf"{re.escape(n)}\s*%", rest)] or numbers)[:3]


def asked_results(repo: Path, paper_text: str, wanted: str) -> list[str]:
    """Where the numbers of the user's message stand, with the heading of each table."""
    places, found = _lines(repo) + _paper_lines(paper_text), {}
    for value in asked_numbers(repo, wanted):
        for n, (file, number, _, line) in enumerate(places):
            if _states(line, value) and len(found) < 20:
                for at in [*(_table_heads(places, n) if "|" in line else []), n]:
                    where, text = places[at], places[at][3]
                    start = max(0, text.find(value) - 120) if len(text) > 220 else 0
                    found.setdefault((where[0], where[1]), f"{where[0]} line {where[1]}: {text[start:start + 220]}")
    return list(found.values())


def results(repo: Path) -> list[str]:
    """README lines that look like results, with their section and the heading of each table."""
    lines, found, section = _lines(repo), [], ""
    for n, (file, number, heading, line) in enumerate(lines):
        ruled = n + 1 < len(lines) and re.fullmatch(r"[|\s:+=-]*-{2,}[|\s:+=-]*", lines[n + 1][3]) is not None
        bare = re.sub(r"https?://[^\s)]+|\d+(?:\.\d+){2,}", " ", line).replace("*", "")  # Neither a link nor a version such as 1.5.0 is a result.
        table = "|" in line and re.search(NUMBER, bare)
        spoken = any(RESULT.search(bare[max(0, m.start() - 90):m.end() + 60]) for m in re.finditer(r"\d\.\d|\d\s*\\?%", bare))
        if ("|" in line and ruled) or ((table or spoken) and not RUNS.search(line)):
            if heading != section:
                found.append(f"Section {heading!r}:")
                section = heading
            found.append(f"{file} line {number}: {line[:220]}")
    return found[:50]


def reached(repo: Path, command: str) -> list[Path]:
    """The Python files that a command runs or loads, or all of them if that cannot be told."""
    return [repo / f for f in imports.reach(repo, command)[0]] or sorted(repo.rglob("*.py"))


def _paper_lines(text: str) -> list[tuple[str, int, str, str]]:
    """Like _lines(), for the paper. The heading of a table row is the caption, which stands right above or below the table."""
    lines, found, n = text.splitlines(), [], 0
    while n < len(lines):
        end = n + 1
        while "|" in lines[n] and end < len(lines) and "|" in lines[end]:
            end += 1
        near = [lines[at] for at in (n - 1, end) if 0 <= at < len(lines) and re.match(r"Table\s+\w+\s*[:.]", lines[at])]
        found += [(PAPER, at + 1, near[0][:110] if near and "|" in lines[n] else "", lines[at]) for at in range(n, end)]
        n = end
    return found


def paper_results(text: str, method: str = "") -> list[str]:
    """The rows that a paper gives for its own method, table by table, and sentences with a result."""
    lines, found, spoken = _paper_lines(text), [], []
    mine = r"\bours?\b|\bthis (work|paper)\b|\bproposed\b" + (rf"|\b{re.escape(method)}\b" if len(method) > 2 else "")
    whole = {line[:len(heading)]: line for heading in {heading for *_, heading, _ in lines if heading} for *_, line in lines if line.startswith(heading)}
    for caption in dict.fromkeys(heading for *_, heading, line in lines if heading and "|" in line and not re.search(r"parameters?\b|settings|statistics", heading, re.I)):
        rows = [(number, line) for _, number, heading, line in lines if heading == caption and "|" in line]
        scored = [row for row in rows if re.search(r"\d\.\d|\d\s*%", row[1])]
        if scored:
            heads = [row for row in rows if row[0] < scored[0][0]][-2:]
            in_column = any(re.search(mine, line, re.I) for _, line in heads)  # Then each row is an experiment, and not a method.
            own = scored[:12] if in_column else [row for row in scored if re.search(mine, row[1], re.I)][:5] or scored[-3:]
            found += [f"Section {whole.get(caption, caption)[:200]!r}:"] + [f"{PAPER} line {number}: {line[:200]}" for number, line in heads + own]
    for _, number, _, line in lines:
        line = re.sub(r"arXiv:\s*[\d.]+", "", line)
        if "|" not in line and not re.match(r"\d+(\.\d+)+\s.{0,70}$", line) and (at := re.search(r"\d+\.\d+\s*%|\d\.\d", line)) and RESULT.search(line[max(0, at.start() - 90):at.end() + 60]):
            spoken.append(f"{PAPER} line {number}: {line[max(0, at.start() - 120):at.end() + 60]}")
    return found[:32] + spoken[:max(4, 12 - len(found))]


def code_of(repo: Path, command: str) -> list[tuple[str, str]]:
    """The code that a command runs, by file. For a notebook, that starts with its own cells."""
    found = [(file.relative_to(repo).as_posix(), _read(file)) for file in reached(repo, command)]
    for book in re.findall(r"[\w./-]+\.ipynb\b", command):
        if notebook(repo, book):
            try:
                cells = json.loads(_read(repo / book))["cells"]
                found.insert(0, (book, "\n".join("".join(c["source"]) for c in cells if c["cell_type"] == "code")))
            except (ValueError, KeyError, TypeError):
                pass  # Not a notebook that can be read. Running it will say so.
    return found


def prints(repo: Path, command: str) -> list[str]:
    """Lines of the code that write out something that looks like a result."""
    found = []
    for place, source in code_of(repo, command):
        lines, until = source.splitlines(), 0
        for number, line in enumerate(lines, 1):
            written = re.search(r"\bprint\b|\blog(ger|ging)?\.\w+\(|\.write\(", line)
            if number <= until or re.match(r"\s*(#|raise\b|assert\b)", line) or not (written or re.search(r"\.format\(|\bf['\"].*\{", line)):
                continue
            rest = 2 if line.count("(") > line.count(")") else 0  # The call goes on over the next lines.
            text = " ".join(part.strip() for part in lines[number - 1:number + rest])
            if RESULT.search(text) and re.search(r"['\"]", text) and "add_argument" not in text:
                until = number + rest
                plain_text = not re.search(r"\{[^{}]*:[^{}]*\.\d+[fe%]?\}|%\d*\.\d+f", text)  # No number is formatted here.
                found.append((plain_text, not written, not re.search("test", text, re.I), f"{place} line {number}: {text[:200]}"))
    return [text for *_, text in sorted(found, key=lambda item: item[:3])][:25]


# What the agent submits ----------------------------------------------------------------------------

def _squeeze(text: str) -> str:
    return re.sub(r"[\s*`$\\]+", "", text).lower()


def _states(text: str, value: str) -> bool:
    """Whether a text has this number by itself, and not as part of a longer one."""
    return re.search(rf"(?<![\d.]){re.escape(value)}(?!\d|\.\d)", text) is not None


def _cells(line: str) -> list[str]:
    return [cell.strip(" *`") for cell in line.strip().strip("|").split("|")]


def _table_heads(places: list[tuple], n: int) -> list[int]:
    """The lines above a table row, back to the start of its table, that name the columns."""
    first = n
    while first and places[first - 1][0] == places[n][0] and "|" in places[first - 1][3]:
        first -= 1
    return list(itertools.takewhile(lambda at: not re.search(r"\d\.\d|\d\s*%|-{3}", places[at][3]), range(first, n)))[:2]


def _table(places: list[tuple], n: int) -> tuple[list[list[str]], list[str]]:
    """The heading rows of the table around a line, and the names of its other rows."""
    first = last = n
    while first and places[first - 1][0] == places[n][0] and "|" in places[first - 1][3]:
        first -= 1
    while last + 1 < len(places) and places[last + 1][0] == places[n][0] and "|" in places[last + 1][3]:
        last += 1
    rows = [_cells(line) for *_, line in places[first:last + 1]]
    scored = [i for i, row in enumerate(rows) if re.search(r"\d\.\d|\d\s*%", " ".join(row[1:]))]
    heads = [row for row in rows[:scored[0] if scored else 0] if len(row) == len(rows[n - first]) and re.search("[A-Za-z]", " ".join(row))]
    return heads, [rows[i][0] for i in scored if i != n - first]


def _column(places: list[tuple], n: int, value: str) -> list[str]:
    """The headings above the table cell that has the value, from top to bottom."""
    at = next((i for i, cell in enumerate(_cells(places[n][3])) if _states(cell, value)), 0)
    return list(dict.fromkeys(row[at][:30] for row in _table(places, n)[0] if at and row[at]))


def _find(repo: Path, paper_text: str, value: str | None, quote: str) -> tuple[list[tuple], int] | None:
    """The quoted line in the README or the paper. Without a value, the first line that fits the quote."""
    # A few words are enough to find the line, but it has to hold the number itself.
    want = _squeeze(re.sub(r"^\s*[\w./-]+ line \d+:", "", quote))  # The lists for the agent start each line like that.
    places = [(file, number, heading, line.replace("*", "")) for file, number, heading, line in _lines(repo) + _paper_lines(paper_text)]
    for n, (*_, line) in enumerate(places):
        if (value is None or _states(line, value)) and want and (want in _squeeze(line) or (len(line) > 20 and _squeeze(line) in want)):
            return places, n
    return None


def _other_unit(value: str, text: str) -> list[str]:
    """The numbers in a text that are the same share, written as a percentage or the other way round.

    An agent that has seen the code print 0.832 writes that for the paper's 83.2, and nothing it is told makes it see the difference.
    """
    number = Decimal(value)
    if abs(number) > 100 or len(number.normalize().as_tuple().digits) < 2:  # 0.5 and 50 are too often two different things.
        return []
    other = number.scaleb(2 if abs(number) <= 1 else -2)
    return [found for found in dict.fromkeys(re.findall(NUMBER, text)) if Decimal(found) == other]


def _shown(places: list[tuple], n: int, value: str) -> str:
    """Where a number stands, for a person to read."""
    file, number, heading, line = places[n]
    at, column = line.find(value), " / ".join(_column(places, n, value))
    line = line if len(line) <= 120 else "..." + line[max(0, at - 70):at + 50] + "..."
    return ", ".join([f"{file} line {number}"] + [f"under {heading[:60]!r}"] * bool(heading) + [f"column {column!r}"] * bool(column)) + f": {line.strip()}"


# "Macro-F1", "macro avg f1", "F1 (macro)", "F1Ma", and "micro- and macro-F1" for both kinds.
F1_KINDS = {f"{kind} F1": rf"{kind}[-_ ]*(?:avg|averaged?)?[-_ ]*f(?:1|-?(?:score|measure))|f1[-_ (]*{kind[:2]}(?:{kind[2:]})?(?![a-z])|{kind}[-_ ]*(?:/|and|&|,)[-_ ]*{other}"
            for kind, other in (("macro", "micro"), ("micro", "macro"))}
FAMILIES = {"AUC": r"auc|roc", "average precision": r"(?<![a-z])ap(?![a-z])|average precision", "F1": r"f1|f-?(score|measure)", "top-5": r"top-?5|@5(?!\d)",
            "accuracy": r"(?<![a-z])acc(uracy|uracies)?(?![a-z])|top-?1(?!\d)|@1(?!\d)",
            "error": r"(?<![a-z])(err(or)?|wer)(?![a-z])", "loss": r"loss", "perplexity": r"ppl|perplexity", "BLEU": r"bleu", "mAP": r"(?<![a-z])map(?![a-z])",
            "MRR": r"(?<![a-z])mrr(?![a-z])", "hits": r"(?<![a-z])h(its?)?@\d", "NDCG": r"ndcg", "IoU": r"(?<![a-z])m?iou(?![a-z])"}


def _families(text: str) -> set[str]:
    found = {name for name, words in F1_KINDS.items() if re.search(words, text, re.I)}
    rest = re.sub("|".join(F1_KINDS.values()), " ", text, flags=re.I)
    found |= {name for name, words in FAMILIES.items() if re.search(words, rest, re.I)}
    if "micro F1" in found:
        found.add("accuracy")  # The same if each item has one label.
    return found - {"accuracy"} if "top-5" in found else found


def _same(one: set[str], other: set[str]) -> bool:
    """Whether two numbers can be the same kind of score. Many papers and scripts only say "F1", and mean one of its two kinds."""
    return bool(one & other) or "F1" in one | other and all(kinds & {"F1", *F1_KINDS} for kinds in (one, other))


def _fitting(printed: list[str], kinds: set[str]) -> list[str]:
    """The labels for this kind of score, those that name it first."""
    fit = [name for name in printed if _same(_families(name), kinds) and not VALIDATION.search(name)]
    return sorted(fit, key=lambda name: not _families(name) & kinds)


def _names(text: str) -> set[str]:
    return {re.sub(r"[-_.]", "", word) for word in re.findall(r"[a-z][\w.-]*[a-z0-9]", text.lower())}


def defaults(repo: Path, command: str) -> dict[str, str]:
    """Which experiment runs and for how long, where the command leaves that to the code."""
    options, fixed, parsed = {}, {}, False
    for file in [] if ".sh" in command else imports.reach(repo, command)[0]:  # A shell script sets options itself.
        try:
            with warnings.catch_warnings(action="ignore"):
                tree = ast.parse(_read(repo / file))
        except (SyntaxError, ValueError):
            continue
        for call in (node for node in ast.walk(tree) if isinstance(node, ast.Call) and getattr(node.func, "attr", "") == "add_argument"):
            names, parsed = [part.value for part in call.args if isinstance(part, ast.Constant) and isinstance(part.value, str)], True
            if names and not any(re.search(rf"(?<!\S){re.escape(name)}(?![\w-])", command) for name in names):
                options.setdefault(max(names, key=len).lstrip("-"), next((k.value for k in call.keywords if k.arg == "default"), None))
        for line in tree.body:  # A plain "dataset = 'cora'" at the top of a script.
            if isinstance(line, ast.Assign) and isinstance(line.targets[0], ast.Name):
                fixed.setdefault(line.targets[0].id, line.value)
    found = {name: value.value for name, value in (options if parsed else fixed).items() if isinstance(value, ast.Constant)}
    # A person reads these in the question. So nothing gets in that could pass for another line of it.
    return {name: str(value) for name, value in found.items() if type(value) in (str, int) and re.fullmatch(r"[\w-]{1,30}", name) and not ASIDE.search(name)
            and (WHICH.search(name) and re.fullmatch(r"[\w./-]{1,30}", value) if isinstance(value, str) else LENGTH.search(name) and value > 0)}


def _measures(places: list[tuple], n: int, value: str) -> set[str]:
    """What kind of score a number is, by the words above it, before it, or in the caption."""
    file, _, heading, line = places[n]
    near = line[max(0, line.find(value) - 40):line.find(value)].rpartition("|")[2]
    # A heading is cut short, and a caption can end with what the table measures. One was cut right before "of accuracy", and a wrong score got through.
    caption = next((said for source, _, _, said in places if heading and source == file == PAPER and said.startswith(heading)), heading)
    return next((found for text in (" ".join(_column(places, n, value)), near, caption) if (found := _families(text))), set())


def doubt(places: list[tuple], n: int, value: str, command: str, label: str, settings: dict[str, str], printed: list[str] | None = None) -> str | None:
    """A sign that the number belongs to another experiment than the command and the label. The table itself gives it away."""
    file, _, heading, line = places[n]
    (heads, rows), column, row = _table(places, n), _column(places, n, value), _cells(line)[0] if "|" in line else ""
    if (of_number := _measures(places, n, value)) and (of_label := _families(label)) and not _same(of_number, of_label):
        # Told only that the code prints this one as well, the scout sent it in 3 of 15 tries. Told that this is the label, in all 15.
        fits, kind = _fitting(printed or [], of_number), " or ".join(sorted(of_number))
        return f"the authors' number is {kind}, but {label!r} is {' or '.join(sorted(of_label))}" + (f". The label for {kind} is {fits[0]!r}" if fits else "")
    for source, number, _, said in places:  # Such as "add --use_cfg to reproduce the reported results".
        if source != PAPER and re.search(r"reproduc|reported|our results|paper'?s results", said, re.I) and not RUNS.search(said):
            if missing := [flag for flag in re.findall(r"(?<![\w-])--[A-Za-z][\w-]+", said) if not re.search(rf"{flag}(?![\w-])", command)]:
                return f"{source} line {number} says {said.strip()[:160]!r}, but the command does not have {missing[0]}"
    average = next((name for name in [*column, row] if re.fullmatch(r"(avg|average|overall)\.?", name.strip(), re.I)), None)
    if average and ".sh" not in command:
        return f"the number is an average over several experiments ({average!r}), and the command runs one. Choose the number of a single one"
    values = [word for word in command.replace("=", " ").split()[1:] if not word.startswith("-") and not word.endswith((".py", ".sh"))]
    left_out = {name: option for option, chosen in settings.items() if not LENGTH.search(option) for name in _names(chosen) - {"data", "dataset", "model", "default"}}
    asked = _names(" ".join(values)) | set(left_out)
    for kind, chosen, others in (("column", " ".join(column), [" ".join(head) for head in heads]), ("row", row, rows),
                                 ("section", heading, [h for f, _, h, _ in places if f == file and _names(h) & _names(heading) - asked])):
        if chosen and not re.search(r"\bours?\b", chosen, re.I) and not asked & _names(f"{chosen} {row or line}") and (instead := asked & _names(" ".join(others))):
            runs = [f"{left_out[name]} {name}, which is the default in the code" if name in left_out else name for name in sorted(instead)]
            return f"the number is from the {kind} {chosen[:60]!r}, but the command is about {', '.join(runs)}"
    alike = [other for other in rows if other != row and re.sub(r"\d+", "#", other) == re.sub(r"\d+", "#", row)]
    given = set(re.findall(r"\d+", " ".join(values)))
    if alike and (missing := [size for size in re.findall(r"\d+", row) if size not in given]):
        return f"the number is from the row {row[:60]!r}, but the command does not have {' or '.join(missing)}. Other rows are: {', '.join(alike[:4])}"
    return None


def tidy_label(label: str) -> str:
    """The fixed words before the number, without the code around them: 'f"Test acc: {acc:.4f}"' is 'Test acc:'."""
    label = re.sub(r"^\s*(?:print|\w+\.\w+)?\s*\(?\s*[fFrRbB]?['\"]", "", label) if re.search(r"['\"]", label) else label
    label = re.split(r"\{|%[-+ 0#]*\d*(?:\.\d+)?[sdfgeir]|['\"]\s*[,)+.%]|\\[nt]", label)[0]
    return " ".join(label.strip().strip("'\"").lstrip("%,;:|*#> ").split())


def texts(code: str) -> str:
    """Everything in quotes, which is all that the code can print. A name like roc_auc_score is not in it."""
    try:
        with warnings.catch_warnings(action="ignore"):  # About old ways to write a text.
            tree = ast.parse(code)
    except (SyntaxError, ValueError):  # Python 2, for example.
        return SPLIT.join(a or b for a, b in re.findall(r"\"([^\"\n]+)\"|'([^'\n]+)'", code))
    notes = {id(node.value) for node in ast.walk(tree) if isinstance(node, ast.Expr)}  # Docstrings.
    found = []
    for node in ast.walk(tree):
        if isinstance(node, ast.JoinedStr):
            found.append("".join(part.value if isinstance(part, ast.Constant) else "{}" for part in node.values))
        elif isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in notes:
            found.append(node.value)
    return SPLIT.join(found)


def _composed(part: str, code: str, command: str) -> bool:
    """Whether the code can put these words together, as "{}_{}: {:.4f}" does with test_roc:"""
    word = r"[\w.@/-]+"
    if not all(w in code.lower() or w in command.lower() for w in re.findall(r"[a-z]+", part.lower())):
        return False
    for text in code.split(SPLIT):
        pieces = HOLE.split(text)
        for end in range(2, len(pieces)):
            for start in range(end - 1):
                fixed = word.join([re.escape(piece) for piece in pieces[start:end - 1]] + [re.escape(pieces[end - 1].rstrip())])
                if re.search(r"\w", part) and re.fullmatch((word if start else "") + fixed, part, re.I):
                    return True
    return False


def _parts(node: ast.expr) -> list[ast.expr]:
    """The pieces of "acc: " + str(acc) or " ".join(["acc:", str(acc)])."""
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        return _parts(node.left) + _parts(node.right)
    if isinstance(node, ast.Call) and getattr(node.func, "attr", "") == "join" and node.args and isinstance(node.args[0], (ast.List, ast.Tuple)):
        return [part for item in node.args[0].elts for part in _parts(item)]
    return [node]


def _can_be_number(node: ast.expr) -> bool:
    if isinstance(node, ast.JoinedStr):
        return bool(node.values) and isinstance(node.values[0], ast.FormattedValue)
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mod):  # "%.3f" % acc
        node = node.left
    elif isinstance(node, ast.Call) and getattr(node.func, "attr", "") == "format":  # "{:.3f}".format(acc)
        node = node.func.value
    return not isinstance(node, ast.Constant) or (HOLE.match(node.value.lstrip()) is not None if isinstance(node.value, str) else node.value is not None)


def _said_before(source: str) -> list[tuple[str, str]] | None:
    """In print("Test:", "acc=", "{:.3f}".format(acc)), the words that open the line and those right before a number. None if Python cannot read the code."""
    try:
        with warnings.catch_warnings(action="ignore"):
            tree = ast.parse(source)
    except (SyntaxError, ValueError):
        return None
    found = []
    for call in sorted((node for node in ast.walk(tree) if isinstance(node, ast.Call)), key=lambda node: (node.lineno, node.col_offset)):
        if re.search(r"(^|\.)print$|\.(info|debug|warning|log)$|\b(stdout|stderr|tqdm)\.write$", ast.unparse(call.func)):
            parts = [part for arg in call.args for part in _parts(arg)]
            said = [part.value if isinstance(part, ast.Constant) and isinstance(part.value, str) else "" for part in parts]
            found += [(said[0], words) for words, after in zip(said, parts[1:]) if re.search("[A-Za-z]", words) and not HOLE.search(words) and _can_be_number(after)]
    return found


def _printed_keys(source: str) -> list[str]:
    """In print({k: mean(v) for k, v in all.items()}) or print(all), the names are the keys of `all`."""
    shown = re.findall(r"\bprint\(\s*(?:\{[^{}]*\bin\s+(\w+)(?:\.items\(\))?\s*\}|(\w+)\s*\))", source)
    return [key for name in dict.fromkeys(a or b for a, b in shown) for key in re.findall(rf"\b{name}\[\s*['\"]([A-Za-z][\w @/-]{{0,30}})['\"]\s*\]", source)]


def labels(repo: Path, command: str) -> list[str]:
    """The words that the code prints right before a number, for the agent to choose from."""
    found, scores = {}, [name for name in _short_texts(repo, command) if re.search(SCORE, name, re.I)]
    for place, source in code_of(repo, command):
        quoted = texts(source).split(SPLIT)
        for text in quoted:
            pieces = HOLE.split(text)
            for n, words in enumerate(pieces[:-1]):
                if re.search(r"[A-Za-z]{2}", words):
                    name = tidy_label(words.splitlines()[-1] if words.strip() else "")
                    before = "" if re.search(r"test|val", name, re.I) else _title(source, text)
                    found.setdefault(f"{before} ... {name}" if before else name, place)
                elif n and words.strip() in (":", "=", "->", "|"):  # A name that is only known when the code runs, such as "{}_{}: {:.4f}".
                    joint = pieces[n - 1] if n > 1 and re.fullmatch(r"[_/-]", pieces[n - 1]) else None
                    for name in scores:
                        for split in ["test"] if joint else [""]:
                            found.setdefault(f"{split}{joint or ''}{name}{words.strip()}", place)
        # print("Test F1:", f1): the number is not in the text itself.
        for opening, words in (said := _said_before(source)) or []:
            name, title = tidy_label(words), tidy_label(opening)
            found.setdefault(f"{title} ... {name}" if title != name and re.search(r"test|val", title, re.I) and not re.search(r"test|val", name, re.I) else name, place)
        for m in [] if said is not None else re.finditer(r"['\"]([^'\"\n{}%]*[A-Za-z][^'\"\n{}%]*)['\"]\s*[,+]\s*(?!\s*f?['\"])", source):
            before = source[source.rfind("\n", 0, m.start()) + 1:m.start()]
            passed_on = re.search(r"(\w+)\(\s*$", before)  # In print(show("test", x)), "test" is not printed itself.
            if re.search(r"\bprint\b|\blog(ger|ging)?\.", before) and not (passed_on and passed_on[1] not in ("print", "info", "debug", "warning", "log")):
                found.setdefault(tidy_label(m[1]), place)
    good = [(not re.search("test", name, re.I), VALIDATION.search(name) is not None, not re.search(SCORE, name, re.I), name, place) for name, place in found.items()
            if len(name) <= MAX_LABEL and RESULT.search(name) and not re.search(r"\btime\b|train", name, re.I)]
    good = [item for item in good if not re.search(r"\bloss|loss\b", item[3], re.I)] or good  # A loss only counts if there is nothing better.
    if not good:
        keys = {key: place for place, source in code_of(repo, command) for key in _printed_keys(source)}
        return [f"{name}   ({place}, a name in what it prints)" for name, place in keys.items()][:15]
    return [f"{name}   ({place})" for *_, name, place in sorted(good, key=lambda item: item[:3])][:15]


def labels_by_script(repo: Path, runs: list[str]) -> list[str]:
    """The labels of several commands, with some from each script. Otherwise the first scripts would fill the list."""
    scripts = {(re.search(r"[\w./-]+\.(?:py|sh|ipynb)\b", run) or [run])[0]: run for run in reversed(runs)}
    each = max(3, 15 // max(1, len(scripts)))
    return list(dict.fromkeys(label for run in reversed(scripts.values()) for label in labels(repo, run)[:each]))[:20]


def _title(source: str, text: str) -> str:
    """The words that open a printed line, as in `print("Test results:", "loss=", a, "acc=", b)`, if they say which data it is about."""
    before = source[:max(0, source.find(text))].splitlines()[-3:]
    start = next((n for n in range(len(before) - 1, -1, -1) if re.search(r"\bprint\b|\blog(ger|ging)?\.", before[n])), None)
    said = re.findall(r"['\"]([^'\"{}%]*)['\"]", "\n".join(before[start:])) if start is not None else []
    return next((tidy_label(words) for words in said if re.search(r"test|val", words, re.I)), "")


def _short_texts(repo: Path, command: str) -> list[str]:
    """Short texts in the files that the command loads, such as the keys of a dict of metrics."""
    return list(dict.fromkeys(t for _, source in code_of(repo, command) for t in texts(source).split(SPLIT) if re.fullmatch(r"[A-Za-z][\w@-]{1,14}", t)))


def _flat(text: str) -> str:
    return " ".join(text.lower().split())


def _follows(words: str, sources: list[str]) -> list[str]:
    """What stands after the label, in each place where the code has it."""
    last = r"\s+".join(re.escape(word) for word in words.split())
    return [m[1] for source in sources for m in re.finditer(rf"{last}((?:[^\n]*\n){{0,1}}[^\n]*)", source, re.I)]


def _word_after(words: str, sources: list[str]) -> str | None:
    """The next words that are printed, if it is never a number that comes next."""
    found = [re.match(r"[\s:=]*['\"]\s*,\s*f?['\"]\s*([A-Za-z][\w ]*)", rest) for rest in _follows(words, sources)]
    return found[0][1].strip() if found and all(found) else None


def _line_with(words: str, sources: list[str]) -> str:
    return next((" ".join(f"{words}{rest}".split())[:200] for rest in _follows(words.split(" ... ")[-1], sources)), "")


def label_parts(label: str, code: str) -> list[str]:
    """Split a label where the code does. `print("Test results:", "loss=", a, "acc=", b)` has "Test results: acc=" in two pieces."""
    return [part for piece in re.split(r"\s*\.\.\.+\s*", label) if piece.strip() for part in _split(piece, code)]


def _split(label: str, code: str) -> list[str]:
    words, code, parts, literal = label.split(), _flat(code), [], False
    while words:
        size = next((n for n in range(len(words), 0, -1) if _flat(" ".join(words[:n])) in code), 0)
        if size or not parts or literal:
            parts.append(" ".join(words[:size or 1]))
        else:  # Words that the code puts together itself stay together.
            parts[-1] += f" {words[0]}"
        literal, words = size > 0, words[size or 1:]
    return parts


def pattern(parts: list[str]) -> str:
    """The number right after the label. If another word comes first, as in "Test results: loss 0.5 acc 0.9", it is a different number.

    PyTorch and NumPy print a number as tensor([0.81], device='cuda:0') or np.float64(0.81). Some code prints 9835/10000 correct.
    """
    words = r"[^\n]*?".join(r"\s+".join(re.escape(word) for word in part.split()) for part in parts)
    wrapped = r"(?:(?:\w+\.)?(?:tensor|[aA]rray|float\d*|int\d*)\([(\[ ]*)?"
    return words + r"[ \t:=|>~*'\"(\[]*" + wrapped + r"(?<![\w@.])(\d+/\d{3,}(?![\d.])|-?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)(?!\w)"


def tolerance(value: str) -> str:
    """1% of the number, but at least one step of its last digit."""
    number = Decimal(value)
    step = Decimal(1).scaleb(min(0, number.as_tuple().exponent))
    return format(max(step, (abs(number) / 100).quantize(step / 10)).normalize(), "f")


def spread(value: str, line: str) -> tuple[str, str] | None:
    """The allowed gap when the authors give their own spread, as in 83.0 ± 0.7. About 95% of single runs land within twice that."""
    found = re.search(rf"(?<![\d.]){re.escape(value)}\s*%?\s*(?:\u00b1|\+/?-|\$?\\pm\$?)\s*(\d+(?:\.\d+)?)", line)
    if not found or not 0 < 2 * Decimal(found[1]) < abs(Decimal(value)) / 5:
        return None
    wide = max(2 * Decimal(found[1]), Decimal(tolerance(value)))
    return str(wide), f"twice the authors' own \u00b1{found[1]}" if wide == 2 * Decimal(found[1]) else ""


def clean_command(command: str) -> str:
    joined = re.sub(r"\\\s*\n", " ", command.strip().strip("`"))
    return " ".join(re.sub(r"^\s*(?:\$|>|%|!)\s*", "", joined).split())


def _check_command(repo: Path, command: str) -> list[str]:
    if not command.isprintable() or not command:
        return ["the command must be one line of plain text"]
    if len(command) > MAX_COMMAND:
        return [f"the command has {len(command)} characters, and a person must be able to read all of it. The most is {MAX_COMMAND}"]
    if re.search(r"\b(pip|conda|apt|apt-get|git|sudo|docker|wget|curl)\b\s", command):
        return ["the command must only run the paper's code. Packages are installed later, by another agent"]
    if left := re.search(r"<[^<>|]+>|\[[^\]]*/[^\]]*\]|\{(?!seed\})[^}]*\}|/path/to|\.\.\.", command):
        return [f"the command still has a placeholder: {left[0]}. Put a real value there, as the README or the code explains"]
    if imports.reach(repo, command)[0] or imports.scripts(repo, command) or notebook(repo, command):
        return []
    files = [p.relative_to(repo).as_posix() for p in sorted(repo.rglob("*.py"))][:20]
    return [f"the command names no file of the repo. Its Python files include: {', '.join(files) or 'none'}"]


def placed(repo: Path, command: str) -> tuple[str, str]:
    """The folder that a command has to start in, and how the command reads there. READMEs often leave the folder out.

    A script that is only found further down gives it away, and so does data next to the script that the code opens by a relative path.
    """
    if moved := re.match(r"cd\s+(\S+?)/?\s*(?:&&|;)\s*(.+)", command):
        if (repo / moved[1]).is_dir() and not moved[1].startswith(("/", "..")):
            return moved[1], moved[2]
        command = moved[2]  # Usually the name of the repo itself, right after git clone.
    named = re.search(r"[\w./-]+\.(?:py|sh|ipynb)\b", command)
    if not named or named[0].startswith(("/", "..")):
        return "", command
    name = named[0].removeprefix("./")
    files = [p.relative_to(repo).as_posix() for p in repo.rglob("*" + Path(name).suffix)]
    file = min((f for f in files if f == name or f.endswith(f"/{name}")), key=len, default="")
    start, own = file.removesuffix(name).strip("/"), posixpath.dirname(file)

    def has(folder: str, path: str) -> bool:
        target = posixpath.normpath(posixpath.join(folder, path))
        return not target.startswith(("..", "/")) and (repo / target).exists()

    if start != own:
        given = [word for word in command.replace("=", " ").split() if re.search(r"[/.]", word) and word != named[0]]
        opened = [text for _, source in code_of(repo, command) for text in texts(source).split(SPLIT) if 0 < len(text) < 200 and not re.search(r"\s", text)]
        opened = [posixpath.dirname(HOLE.split(text)[0]) if HOLE.search(text) else text for text in opened]
        here = [path for path in opened if path and has(own, path) and not has(start, path)]
        there = [path for path in given + [p for p in opened if "/" in p] if has(start, path) and not has(own, path)]
        if name.endswith(".ipynb") or (here and not there):  # Jupyter always starts a notebook in its own folder.
            start = own
    return start, command.replace(named[0], posixpath.relpath(file, start or "."), 1) if file else command


def notebook(repo: Path, command: str) -> str | None:
    found = re.search(r"[\w./-]+\.ipynb\b", command)
    return found[0].removeprefix("./") if found and (repo / found[0]).is_file() else None


def build(known: dict, repo: Path, paper_text: str, needs: dict, command: str, value: str, quote: str, label: str) -> tuple[dict | None, list[str]]:
    """The claim that a person will be asked about, or what is wrong with the agent's choice."""
    command, given = clean_command(command), str(value)
    value = re.sub(r"(?<=\d)\s*(?:±|\+/?-|\\pm).*", "", given.replace("%", "").replace(",", "")).strip()  # "83.3±0.4" is 83.3.
    try:
        if not Decimal(value).is_finite():
            raise InvalidOperation
    except InvalidOperation:
        ends = re.findall(NUMBER, re.sub(r"(?<=\d)\s*[-\u2013]\s*(?=\d)", " to ", given))
        asked = asked_numbers(repo, known.get("wanted", ""))
        choose = (f"Choose one of these: {' or '.join(ends[:4])}" if len(ends) > 1 else f"The user asked for {asked[0]}" if asked else "For example: 81.5")
        return None, [f"value must be one number, not {given[:40]!r}. {choose}"]
    problems = _check_command(repo, command)
    wanted, found = known.get("wanted", ""), _find(repo, paper_text, value, quote)
    for number in [] if found or _states(wanted, value) else _other_unit(value, f"{quote} {wanted}"):
        if (there := _find(repo, paper_text, number, quote)) or _states(wanted, number):
            value, found = number, there
            break
    if found:
        source, line = _shown(*found, value), found[0][found[1]][3]
    else:
        source, line = f"your message: {wanted[:120]}", wanted
    if not found and not _states(wanted, value):
        near = _find(repo, paper_text, None, quote)
        has = list(dict.fromkeys(re.findall(NUMBER, re.sub(r"(?:±|\+/?-|\\pm)\s*\d+(?:\.\d+)?", " ", near[0][near[1]][3])))) if near else []
        problems.append(f"the quoted line does not have {value}. It has {', '.join(has[:8])}. Send one of these as `value`, or quote the line that has {value}" if has else
                        f"no line of the README or the paper has {value} together with that quote. Copy the whole line that has the number, exactly")
    words = tidy_label(label)
    sources = [] if problems else [source for _, source in code_of(repo, command)]
    code = SPLIT.join(texts(source) for source in sources)
    if not problems:
        if not words or not re.search(r"[A-Za-z]", words) or len(words) > MAX_LABEL:
            problems.append(f"label must be the few words that the code prints right before the number, such as 'Test accuracy:', not {label[:60]!r}")
        elif not all(_flat(part) in _flat(code) or _composed(part, code, command) for part in label_parts(words, code)):
            seen = labels(repo, command) or prints(repo, command)[:12]
            kind = _families(words) or (_measures(*found, value) if found else set())
            alike = _fitting([one.split("   (")[0] for one in seen], kind)
            problems.append(f"the code that this command runs does not print the words {words!r}. " + (f"The label is probably {alike[0]!r}. " if alike else "")
                            + "It prints: " + " || ".join(seen or ["nothing that looks like a result"]))
        elif VALIDATION.search(words) and not VALIDATION.search(quote) and (tests := [n for n in labels(repo, command) if re.search("test", n, re.I)]):
            problems.append(f"{words!r} is a score on validation data, but the authors' number is a test result. The code prints: {' || '.join(tests[:6])}")
        elif next_words := _word_after(label_parts(words, code)[-1], sources):
            problems.append(f"right after {words!r} the code prints {next_words!r}, not the number. The label must end with the words directly before "
                            f"the number, such as {words + ' ... accuracy='!r}, if that is what this line prints: {_line_with(words, sources)}")
        if _states(command, value):
            problems.append(f"the claimed number {value} is in the command itself")
    if problems:
        return None, problems
    percent = 1 < abs(Decimal(value)) <= 100 and ("%" in given + source or re.search(SCORE, f"{words} {source}", re.I) is not None)
    book, parts, (folder, run), settings = notebook(repo, command), label_parts(words, code), placed(repo, command), defaults(repo, command)
    if book:
        run = f"python {posixpath.relpath('repro_notebook.py', folder or '.')}"
    chosen_by = ("the README" if any(_squeeze(command) in _squeeze(line) for *_, line in _lines(repo)) else "the user, in the message"
                 if _squeeze(asked_command(repo, wanted) or "?") == _squeeze(command) else "an agent, because the README has no such line")
    if folder and not command.startswith("cd "):
        chosen_by += f". The harness added the folder {folder}, where its files are"
    allowed, why = spread(value, line) or (tolerance(value), "")
    return {
        **{k: known[k] for k in ("id", "open", "repo", "commit", "paper", "title")}, "source": source, "command": "python repro_notebook.py" if book else command,
        "run": f"cd {shlex.quote(folder)} && {run}" if folder else run, **({"notebook": book} if book else {}), "eval_files": sorted(p.relative_to(repo).as_posix() for p in reached(repo, command)[:200]),
        "metric": {"label": " ... ".join(parts), "pattern": pattern(parts), "pick": "last", "percent": percent},
        "value": value, "tolerance": allowed, "tolerance_from": why, "runs": 2, "deterministic": False, "unseeded": True,
        "timeout_s": RUN_SECONDS, "needs": needs, "command_from": chosen_by,
        "claim_from": "an agent, after the user had named the number" if value in asked_numbers(repo, wanted) else "an agent",
        "defaults": ", ".join(f"{name} {chosen}" for name, chosen in sorted(settings.items(), key=lambda item: item[1].isdigit()))[:120],
        "doubt": found and doubt(*found, value, command, words, settings, [one.split("   (")[0] for one in labels(repo, command)]),
    }, []


def run_line(claim: dict) -> str:
    """The command as it runs, with the folder that it starts in."""
    return claim.get("run") or claim["command"]


def question(claim: dict, room: int) -> str:
    """What the person reads. The command is always shown whole; the rest gives way to it."""
    by = next((said for start, said in (("the README", ""), ("the user", " (as you asked)")) if claim["command_from"].startswith(start)), " (not in the README)")
    lines = [f"Code: {claim['repo'].removeprefix('https://')}", f"Run{by}: {claim.get('notebook') or run_line(claim)}",
             f"Must give: {claim['value']}, give or take {claim['tolerance']}" + (f" ({why})" if (why := claim["tolerance_from"]) else ""),
             f"Read from: the last number printed after \"{claim['metric']['label']}\""]
    left, more = room - len("\n".join(lines)) - 2, {}
    for name, text, most in (("Doubtful", claim.get("doubt"), 170), ("Found in", claim["source"], 190), ("Default in the code", claim.get("defaults"), 100), ("Paper", claim.get("title"), 100)):
        if text and left > len(name) + 30:
            whole, size = f"{name}: {text}", min(left, most)
            more[name] = whole if len(whole) <= size else whole[:size - 4] + " ..."
            left -= len(more[name]) + 1
    if "Default in the code" in more:  # Belongs to the command.
        lines.insert(2, more.pop("Default in the code"))
    return "\n".join([*lines, *more.values()])
