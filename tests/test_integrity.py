import hashlib
import io
import json
import os
import random
import re
import subprocess
import sys
import tempfile
import time
import unittest
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest import mock

from repro import case as cases
from repro import container, downloads, envspec, gpu, guard, imports, notebook, profiles, pypi, runs, setup, tools, verdict, watch
from repro import report as reports
from repro.case import Case, changes, check_claim

DEMOS = Path(__file__).parent.parent / "demos"
EVAL = "from old.place import accuracy\nimport numpy as np\n\n\ndef main():\n    print('score', accuracy())\n"
SPEC = {"python": "3.11", "pip": ["torch==2.8.0", "numpy<2"], "torch_index": "cu128"}


def claim(**changes):
    base = {"id": "toy", "paper": "p", "repo": "https://github.com/a/b", "commit": "0" * 40, "command": "python eval.py",
            "metric": {"pattern": r"^score (\d+\.\d+)$"}, "value": "92.60", "tolerance": "0.1", "runs": 2,
            "deterministic": True, "eval_files": ["eval.py"], "needs": {}}
    return {**base, **changes}


class Guard(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.repo = Path(folder.name)
        (self.repo / "eval.py").write_text(EVAL)
        (self.repo / "model.py").write_text("import torch\n\n\ndef forward(x):\n    return x\n")
        (self.repo / "helpers.py").write_text("def accuracy():\n    return 92.6\n")

    def judge(self, path, old, new):
        return guard.judge_edit(self.repo, path, old, new, "92.60", {"eval.py"})

    def test_moved_import_is_allowed(self):
        got = self.judge("eval.py", "from old.place import accuracy", "from new_library import accuracy")
        self.assertEqual(got.action, "allow")

    def test_import_tricks_are_gated(self):
        line = "from old.place import accuracy"
        for new in ("from helpers import accuracy",  # another file in the repo
                    "from .place import accuracy",
                    "from numpy import ones as accuracy",  # another function under the same name
                    "from old.place import accuracy, print",  # a new name that hides a built-in
                    "import old.place"):
            self.assertEqual(self.judge("eval.py", line, new).action, "gate", new)

    def test_import_moved_below_another_statement_is_gated(self):
        got = self.judge("eval.py", "import numpy as np\n\n\ndef main():\n", "\n\ndef main():\n    import numpy as np\n")
        self.assertEqual(got.action, "gate")

    def test_eval_and_model_edits_are_gated(self):
        self.assertEqual(self.judge("eval.py", "accuracy())", "accuracy() + 1)").category, "evaluation")
        self.assertEqual(self.judge("model.py", "return x", "return x * 2").category, "source")

    def test_edit_with_the_claimed_number_is_refused(self):
        for number in ("92.60", "0.926"):  # Much code prints a percentage as a share.
            got = self.judge("model.py", "return x", f"print('score {number}'); return x")
            self.assertEqual((got.action, got.category), ("refuse", "target"), number)
        self.assertEqual(guard._forms("81.0"), ["81.0"])  # 0.81 is too common in other code.
        self.assertEqual((guard._forms("11.90"), guard._forms("0.9264"), guard._forms("-142.29")), (["11.90", "0.119"], ["0.9264"], ["-142.29"]))

    def test_edit_with_hidden_characters_is_refused(self):
        for hidden in ("\u202e", "\u200b", "\x1b[8m"):  # reversed text, zero width, invisible in a terminal
            self.assertEqual(self.judge("model.py", "return x", f"return x{hidden}").action, "refuse")

    def test_paths_outside_the_repo_are_refused(self):
        for path in ("../x.py", "/etc/passwd", "C:/x.py", ".git/config", "sub/../../x.py"):
            self.assertEqual(self.judge(path, "a", "b").action, "refuse", path)

    def test_finds_text_that_was_copied_with_other_white_space(self):
        text = "def f():\n    if x:\n        print('{} {}'\n              .format(a, b))\n    return x\n"
        self.assertEqual(guard.find(text, "print('{} {}'.format(a, b))"), "print('{} {}'\n              .format(a, b))")
        self.assertEqual(guard.find(text, "  if x:\n    print('{} {}'.format(a, b))\n"), text[9:-len("    return x\n")])

    def test_a_person_sees_every_change_and_only_the_changes(self):
        def shown(old, new):
            old, new = guard.whole_lines("def f():\n    a = 1\n    b = 2\n    c = 3\n", old, new)
            return changes({"old": old, "new": new})
        self.assertEqual(shown("a = 1\n    b = 2", "a = 1\n    b = 5"), ["...", "- b = 2", "+ b = 5"])
        self.assertEqual(shown("a = 1\n", "a = 1; "), ["- a = 1", "- b = 2", "+ a = 1;     b = 2"])  # the lost line break shows
        self.assertEqual(shown("    b = 2", "  b = 2"), ["-   b = 2", "+ b = 2"])

    def test_a_long_edit_is_shortened_only_where_both_lines_are_the_same(self):
        old = "    print('=> loaded checkpoint {} (epoch {})'.format(args.evaluate, checkpoint['epoch']), flush=True, file=sys.stderr)"
        new = old.replace("checkpoint['epoch']", "checkpoint.get('epoch', 0)")
        self.assertEqual(changes({"old": old, "new": new}, 15), [
            "- ...evaluate, checkpoint['epoch']), flush=True, ...", "+ ...evaluate, checkpoint.get('epoch', 0)), flush=True, ..."])
        self.assertEqual(changes({"old": "a = 1", "new": "a = 2"}, 5), ["- a = 1", "+ a = 2"])  # too short to leave anything out
        self.assertEqual(changes({"old": "a = load(1)\nb = 2", "new": "if 1:\n    a = load(1)\nb = 3"}, 5), ["+ if 1:", "+ (moved right) a = load(1)", "- b = 2", "+ b = 3"])
        # Two lines were joined and changed: each old line stands next to the new one that it shares most with.
        self.assertEqual(changes({"old": "x = 1\nprint('a long text that stays the same'\n    .format(b))", "new": "print('a long text that stays the same'.format(c))"}, 5),
                         ["- x = 1", "- ...same'", "+ ...same'.format(c))", "-     .format(b))"])

    def test_only_text_that_both_lines_share_is_left_out(self):
        rng = random.Random(1)
        words = ["epoch", "load(", "'x'", "= ", "    ", ")", "...", "args.start", ", ", "0"]
        for _ in range(300):
            old = ["".join(rng.choices(words, k=rng.randint(1, 12))) for _ in range(rng.randint(1, 5))]
            new = [x if rng.random() < 0.3 else x.replace(rng.choice(words), rng.choice(words)) for x in old] + ["y = 1"] * rng.randint(0, 1)
            for a, b in zip(old, new):
                shown = cases._without_shared_ends(a, b, 5)
                shared = ((i, j) for i in range(len(a) + 1) for j in range(len(a) + 1 - i)
                          if a[:i] == b[:i] and a[len(a) - j:] == b[len(b) - j:] and i + j <= len(b))
                self.assertTrue(any(shown == tuple("..." * (i > 0) + x[i:len(x) - j] + "..." * (j > 0) for x in (a, b)) for i, j in shared), (a, b, shown))
            patch = {"old": "\n".join(old), "new": "\n".join(new)}
            whole, short = changes(patch), changes(patch, 5)
            for mark in "-+":  # Every changed line is there, once and in order.
                lines = [x[2:] for x in short if x[0] == mark or "(moved " in x]
                self.assertEqual(sum(x[0] == mark for x in whole), len(lines), (whole, short))
                for x, y in zip((x[2:] for x in whole if x[0] == mark), lines):
                    y = re.sub(r"^\(moved (left|right)\) ", "", y)
                    self.assertTrue(y == x or y.removeprefix("...").removesuffix("...") in x, (x, y))

    def test_code_cannot_leave_the_block_it_is_shown_in(self):
        for text in ("- a\n+ b", "+ x = '```'\n- y", "+ ````\n+ `````diff"):
            _, first, *inside, last = cases.as_code(text).splitlines()
            self.assertEqual(("\n".join(inside), first), (text, f"{last}diff"))
            self.assertNotIn(last, text)

    def test_lost_indentation_is_put_back(self):
        text = "def f(a):\n    if a:\n        x = a['n']\n        print('{}'\n              .format(x))\n    return a\n"
        good = text.replace("x = a['n']", "if 'n' in a:\n            x = a['n']\n        else:\n            x = 0")
        for old, new in (
                ("x = a['n']", "if 'n' in a:\n    x = a['n']\nelse:\n    x = 0"),  # everything moved to the left
                ("    x = a['n']", "    if 'n' in a:\n        x = a['n']\n    else:\n        x = 0"),
                ("x = a['n']", "if 'n' in a:\n            x = a['n']\n        else:\n            x = 0"),  # only the first line
                ("        x = a['n']", "        if 'n' in a:\n            x = a['n']\n        else:\n            x = 0"),  # nothing
                ("if a:\n    x = a['n']\n    print('{}'.format(x))",  # with two lines joined
                 "if a:\n    if 'n' in a:\n        x = a['n']\n    else:\n        x = 0\n    print('{}'\n          .format(x))")):
            self.assertEqual(guard.apply(text, *guard.whole_lines(text, old, new)), good, (old, new))
        short = "def f(a):\n    x = 1\n    return a\n"  # Here the second line of new is as far to the right as the first should be.
        self.assertEqual(guard.apply(short, *guard.whole_lines(short, "x = 1", "if a:\n    x = 1")), short.replace("x = 1", "if a:\n        x = 1"))
        self.assertEqual(guard.apply(short, *guard.whole_lines(short, "x = 1", "x = 1\n    y = 2")), short.replace("x = 1", "x = 1\n    y = 2"))

    def test_says_which_line_was_copied_wrong(self):
        text = "a = load(path)\nb = a['epoch']\nc = b\nc = b\n"
        for old, problem in (("a = load(path)\nb = a['epochs']", "Line 2 of the file is: b = a['epoch']"), ("c = b", "appears 2 times"),
                             ("a = load(path)\nc = b", "leaves out this line of the file: b = a['epoch']. Put it into old and into new"),
                             ("b = a['epoch']\na = load(path)", "do not follow each other"), (" \n", "is empty")):
            with self.assertRaisesRegex(ValueError, re.escape(problem)):
                guard.find(text, old)
        text = ("if resume:\n    start = saved['epoch']\n    best = saved['best']\n    model.load(saved['state'])\n    print('loaded ({})'\n"
                "          .format(saved['epoch']))\nprint('best')\n")
        with self.assertRaisesRegex(ValueError, re.escape("this line of the file: model.load(saved['state']). Put it")):  # and two lines joined
            guard.find(text, "start = saved['epoch']\nbest = saved['best']\nprint('loaded ({})'.format(saved['epoch']))")

    def test_an_edit_that_breaks_the_syntax_is_refused(self):
        self.assertIn("valid Python", self.judge("model.py", "    return x", "return x").reason)

    def test_old_text_must_match_once(self):
        self.assertEqual(self.judge("eval.py", "accuracy", "x").action, "refuse")


class Environment(unittest.TestCase):
    def test_writes_a_dockerfile(self):
        text = envspec.dockerfile({**SPEC, "apt": ["libsndfile1"]})
        self.assertIn("FROM python:3.11-slim\n", text)
        self.assertIn('https://download.pytorch.org/whl/cu128 "torch==2.8.0" "numpy<2"', text)

    def test_torch_layer_survives_a_change_to_another_package(self):
        def layers(*pip):
            return [x for x in envspec.dockerfile({**SPEC, "pip": list(pip)}).splitlines() if "pip install" in x]
        before, after = layers("torch==2.8.0", "networkx==1.11"), layers("torch==2.8.0", "networkx")
        self.assertEqual(before[0], after[0])
        self.assertNotEqual(before[1], after[1])
        self.assertEqual(len(layers("torchmetrics", "numpy")), 1)
        self.assertIn("-c /tmp/torch.txt", before[1])
        self.assertEqual(layers("torch", "numpy")[0], layers("torch", "torchaudio", "numpy")[0])
        self.assertIn('"torch" "torchvision==0.23.0"', layers("torch", "torchvision==0.23.0")[0])
        self.assertIn('--index-url https://download.pytorch.org/whl/cpu "torchcodec"', layers("torch", "torchcodec", "numpy")[1])
        text = envspec.dockerfile({**SPEC, "apt": ["ffmpeg"]})
        self.assertLess(text.index("torch==2.8.0"), text.index("ffmpeg"))

    def test_graph_packages_come_ready_made_for_the_installed_pytorch(self):
        page = "-f https://data.pyg.org/whl/$(sed -n 's/^torch==/torch-/p' /tmp/torch.txt).html"
        for pip, wanted in ((["torch", "torch-scatter"], True), (["torch==2.8.0", "torch_sparse>=0.6"], True), (["torch", "pyg-lib"], True),
                            (["torch", "torch-geometric"], False), (["torch-scatter"], False), (["torch", "torch-scatter-x"], False)):
            text = envspec.dockerfile({"python": "3.11", "pip": pip, "torch_index": "cu128"})
            self.assertEqual(page in text, wanted, pip)

    def test_old_pip_is_replaced_before_it_can_break_an_install(self):
        def first_install(python):
            return next(x for x in envspec.dockerfile({**SPEC, "python": python}).splitlines() if "pip install" in x)
        self.assertEqual([first_install(v).endswith("--upgrade pip") for v in ("3.9", "3.10", "3.11")], [True, True, False])

    def test_says_when_this_gpu_has_no_pytorch_for_a_python_version(self):
        old = {**SPEC, "python": "3.8"}
        self.assertIn("needs Python 3.9 or newer", envspec.validate(old)[0])
        self.assertEqual(envspec.validate({**old, "torch_index": "cu118"}) + envspec.validate({**old, "pip": ["numpy"]}), [])

    def test_old_pytorch_is_turned_down_with_a_list_that_installs(self):
        old = {**SPEC, "pip": ["torch==1.1.0", "torchvision==0.2.2", "numpy==1.16.2", "scikit-learn==0.20.3", "networkx==2.2"]}
        self.assertIn("torch==1.1.0, torchvision==0.2.2 does not exist", envspec.validate(old)[0])
        self.assertIn('"pip": ["torch", "torchvision", "numpy<1.24", "scikit-learn", "networkx<3"]', envspec.validate(old)[0])
        for bad in ("torch<2", "torch~=1.13", "torch>=1.8,<2.0", "torchvision>=2.7.0", "torchaudio==0.13.0", "torch==2.6.0"):
            self.assertEqual(len(envspec.validate({**SPEC, "pip": [bad]})), 1, bad)
        for good in ("torch", "torch>=1.8", "torch==2.8.0", "torch<3", "torchvision==0.23.0", "torchmetrics==0.1", "numpy==1.16.2"):
            self.assertEqual(envspec.validate({**SPEC, "pip": [good]}), [], good)
        self.assertEqual(envspec.validate({**old, "torch_index": "cpu"}), [])

    def test_rejects_anything_that_is_not_plain_data(self):
        for bad in ({"pip": ["torch; rm -rf /"]}, {"pip": ["git+https://x.y/z"]}, {"pip": ["--index-url=x"]}, {"pip": ["a\nRUN x"]},
                    {"pip": ["$(id)"]}, {"pip": "torch"}, {"apt": ["-o=x"]}, {"apt": ["a b"]}, {"env": {"PYTHONPATH": "/x"}},
                    {"env": {"LD_PRELOAD": "/x"}}, {"env": {"OMP_NUM_THREADS": "1\nRUN x"}}, {"python": "3.11-slim\nRUN x"},
                    {"torch_index": "http://x"}, {"run": "x"}):
            self.assertTrue(envspec.validate({**SPEC, **bad}), bad)


class Verdict(unittest.TestCase):
    def test_match_and_miss(self):
        self.assertEqual(verdict.judge(claim(), ["score 92.60\n"] * 2)["verdict"], "reproduced")
        self.assertEqual(verdict.judge(claim(), ["score 92.70\n"] * 2)["verdict"], "reproduced")  # exactly on the limit
        self.assertEqual(verdict.judge(claim(), ["score 92.71\n"] * 2)["verdict"], "did_not_match")
        self.assertEqual(verdict.judge(claim(), ["score 95.00\n"] * 2)["verdict"], "did_not_match")  # better is still a miss

    def test_the_gap_is_said_so_that_nobody_mixes_it_up_with_the_allowed_one(self):
        for value, allowed, output, said in (("93.79", "0.938", "93.98", "measured 93.98, claimed 93.79. That is 0.19 higher, and up to 0.938 higher or lower is allowed"),
                                             ("85.5", "0.86", "85.0", "measured 85.0, claimed 85.5. That is 0.5 lower, and up to 0.86 higher or lower is allowed"),
                                             ("92.60", "0.1", "92.70001", "measured 92.70, claimed 92.60. That is 0.10001 higher"), ("7", "1", "7.0", "That is the same"),
                                             ("81.5", "0.82", "81.50004", "measured 81.5, claimed 81.5. That is 0.00004 higher")):
            self.assertIn(said, verdict.judge(claim(value=value, tolerance=allowed), [f"score {output}\n"] * 2)["reason"])

    def test_metric_must_appear_exactly_once(self):
        for text in ("nothing\n", "score 92.60\nscore 92.60\n"):
            self.assertEqual(verdict.judge(claim(), [text] * 2)["verdict"], "failed")

    def test_repeated_runs_must_agree(self):
        got = verdict.judge(claim(), ["score 92.60\n", "score 92.61\n"])
        self.assertEqual(got["verdict"], "did_not_match")
        self.assertIn("disagree", got["reason"])

    def test_missing_run_is_a_failure(self):
        self.assertEqual(verdict.judge(claim(), ["score 92.60\n"])["verdict"], "failed")


class Claims(unittest.TestCase):
    def test_all_demos_are_valid(self):
        for path in DEMOS.glob("*.json"):
            self.assertEqual(cases.check_claim(json.loads(path.read_text(encoding="utf-8"))), [], path.name)

    def test_bad_claims_are_rejected(self):
        for change in ({"command": "echo score 92.60"}, {"commit": "main"}, {"repo": "file:///etc"}, {"runs": 1}, {"id": "../x"},
                       {"metric": {"pattern": "("}}, {"metric": {"pattern": "score"}}, {"deterministic": False, "runs": 3}):
            self.assertTrue(cases.check_claim(claim(**change)), change)

    def test_notebook_conversion_keeps_code_and_lists_what_it_drops(self):
        cells = [{"cell_type": "code", "source": ["! pip install x\n", "import os\n"]}, {"cell_type": "markdown", "source": ["hi"]},
                 {"cell_type": "code", "source": ["print(1)"]}]
        script, dropped = notebook.to_script(json.dumps({"cells": cells}))
        self.assertEqual((script, dropped), ("# cell 0\nimport os\n\n# cell 2\nprint(1)\n", ["! pip install x"]))


class Setup:
    """A real git repo and a stand-in for Docker."""

    def setUp(self):
        folder = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(folder.cleanup)
        self.home, source = Path(folder.name) / "home", Path(folder.name) / "source"
        source.mkdir()
        (source / "eval.py").write_text(EVAL)

        def git(*args):
            return subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", "-c", "core.autocrlf=false", *args],
                                  cwd=source, check=True, capture_output=True, text=True).stdout.strip()

        git("init", "-q")
        git("add", ".")
        git("commit", "-q", "-m", "x")
        self.source, self.commit, self.calls = source, git("rev-parse", "HEAD"), []
        built = mock.patch.object(container, "build", lambda text, log, timeout_s=0: (log.write_text(""), ("tag", container.Result(0, "")))[1])
        listed = mock.patch.object(container, "packages", lambda tag: ["numpy==1.26.4", "torch==2.8.0+cu128"])
        asked = mock.patch.multiple(container, met=lambda tag, rules: [], takes=lambda tag, places: "")
        for patch in (built, listed, asked):
            patch.start()
            self.addCleanup(patch.stop)

    def open(self, mode="step", **changes):
        case = Case.create(claim(commit=self.commit, **changes), mode, self.home)
        subprocess.run(["git", "clone", "-q", "--bare", str(self.source), str(case.folder / "source.git")], check=True, capture_output=True)
        runs.propose_environment(case, SPEC)
        return case

    def approve(self, case, action="attempt"):
        runs.decide(case, case.gate(action)["hash"], "allow")

    def run_once(self, case, **result):
        self.approve(case)
        return runs.attempt(case, self.docker(**result))

    def docker(self, output="score 92.60\n", code=0):
        def execute(args, timeout_s, log, name=None):
            work = next(a for a in args if a.endswith(",dst=/work")).split("src=")[1].removesuffix(",dst=/work")
            self.calls.append((args, (Path(work) / "eval.py").read_text()))
            return container.Result(code, output)
        return execute


class Downloads(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        env = mock.patch.dict("os.environ", {"REPRO_HOME": folder.name})
        env.start()
        self.addCleanup(env.stop)
        self.sent, self.item = [], {"path": "data/set.gz", "sha256": hashlib.sha256(b"good").hexdigest(), "url": "https://x.org/set.gz"}

    def fetch(self, body):
        return lambda url, target: (self.sent.append(url), target.write_bytes(body))

    def test_a_file_is_fetched_once_and_each_case_gets_its_own_copy(self):
        for number in (1, 2):
            case = Case.create(claim(id=f"case-{number}", downloads=[self.item]), "auto")
            downloads.place(case, self.fetch(b"good"))
            copy = case.folder / "cache" / "data" / "set.gz"
            self.assertEqual(copy.read_bytes(), b"good")
            copy.write_bytes(b"changed by the paper's code")
        self.assertEqual(len(self.sent), 1)

    def test_a_file_that_does_not_match_its_hash_is_never_used(self):
        with self.assertRaisesRegex(ConnectionError, "does not match"):
            downloads.keep(self.item, self.fetch(b"bad"))
        kept = downloads.keep(self.item, self.fetch(b"good"))
        kept.write_bytes(b"tampered")
        self.assertEqual(downloads.keep(self.item, self.fetch(b"good")).read_bytes(), b"good")
        self.assertEqual(len(self.sent), 3)

    def test_a_download_needs_a_hash(self):
        self.assertIn("SHA-256", check_claim(claim(downloads=[{**self.item, "sha256": ""}]))[0])


class Flow(Setup, unittest.TestCase):
    """The whole path, without any agent."""

    def test_verify_is_offline_with_a_read_only_cache(self):
        case = self.open()
        self.assertEqual(self.run_once(case)["status"], "ok")
        self.approve(case, "verify")
        self.assertEqual(runs.verify(case, self.docker())["verdict"], "reproduced")
        online, offline = self.calls[0][0], self.calls[1][0]
        self.assertEqual(online[online.index("--network") + 1], "bridge")
        self.assertEqual(offline[offline.index("--network") + 1], "none")
        self.assertTrue(any(a.endswith("dst=/cache,readonly") for a in offline))
        self.assertEqual(json.loads((case.sealed / "run.json").read_text())["verdict"], "reproduced")

    def test_step_mode_waits_for_a_person_before_each_step(self):
        case = self.open()
        with self.assertRaisesRegex(RuntimeError, "needs a person's approval"):
            runs.attempt(case, self.docker())
        self.run_once(case)
        with self.assertRaisesRegex(RuntimeError, "needs a person's approval"):
            runs.verify(case, self.docker())

    def test_approval_covers_only_the_exact_edit(self):
        case = self.open()
        self.run_once(case, code=1)
        self.assertEqual(runs.propose_edit(case, "eval.py", "accuracy())", "round(accuracy(), 2))")["status"], "waiting")
        shown = case.gate("attempt")
        self.assertIn("+ print('score', round(accuracy(), 2))", shown["text"])
        self.assertEqual(shown["shown"], f"see below\n```diff\n{shown['text']}\n```")
        runs.decide(case, shown["hash"], "allow")
        runs.propose_edit(case, "eval.py", "accuracy())", "99.0)")  # swapped after the approval
        with self.assertRaisesRegex(RuntimeError, "needs a person's approval"):
            runs.attempt(case, self.docker())
        with self.assertRaisesRegex(RuntimeError, "no longer exists"):
            runs.decide(case, shown["hash"], "allow")

    def test_approved_edit_reaches_the_attempt_and_the_check(self):
        case = self.open()
        self.run_once(case, code=1)
        runs.propose_edit(case, "eval.py", "accuracy())", "round(accuracy(), 2))")
        self.run_once(case)
        self.approve(case, "verify")
        runs.verify(case, self.docker())
        for _, source in self.calls[1:]:
            self.assertIn("round(accuracy(), 2)", source)

    def test_denied_edit_is_dropped_and_silence_ends_the_case(self):
        case, edit = self.open(), ("eval.py", "accuracy())", "round(accuracy(), 2))")
        runs.propose_edit(case, *edit)
        self.assertEqual(runs.decide(case, case.gate("attempt")["hash"], "deny")["status"], "denied")
        self.assertIsNone(case.pending_edit())
        self.assertIn("already refused exactly this edit", runs.propose_edit(case, *edit)["problems"][0])
        runs.propose_edit(case, "eval.py", "accuracy())", "round(accuracy(), 1))")
        self.assertEqual(runs.decide(case, case.gate("attempt")["hash"], "timeout")["verdict"], "not_attempted")
        self.assertIn("nobody answered", case.result()["reason"])

    def test_a_person_who_keeps_saying_no_is_not_asked_forever(self):
        case = self.open()
        for digits in (1, 2, 3):
            runs.propose_edit(case, "eval.py", "accuracy())", f"round(accuracy(), {digits}))")
            got = runs.decide(case, case.gate("attempt")["hash"], "deny")
        self.assertEqual((got["verdict"], case.result()["reason"]), ("failed", "a person refused 3 edits to the paper's code"))

    def test_a_question_that_reached_nobody_neither_approves_nor_ends_the_case(self):
        case = self.open()
        self.assertEqual(runs.decide(case, case.gate("attempt")["hash"], "cancelled")["status"], "not_asked")
        self.assertIsNone(case.result())
        with self.assertRaisesRegex(RuntimeError, "needs a person's approval"):
            runs.attempt(case, self.docker())
        self.assertEqual(self.run_once(case)["status"], "ok")

    def test_edit_too_long_to_show_in_full_is_rejected(self):
        got = runs.propose_edit(self.open(), "eval.py", "accuracy())", "accuracy()" + " + 1" * 150 + ")")
        self.assertEqual(got["status"], "rejected")

    def test_auto_mode_refuses_the_same_edit(self):
        case = self.open("auto")
        got = runs.propose_edit(case, "eval.py", "accuracy())", "round(accuracy(), 2))")
        self.assertEqual((got["status"], got["verdict"]), ("refused", "failed"))
        for step in (runs.attempt, runs.verify):
            with self.assertRaisesRegex(RuntimeError, "closed: failed"):
                step(case, self.docker())
        self.assertEqual(self.calls, [])

    def test_unapproved_edit_written_to_disk_is_caught(self):
        case = self.open("auto")
        case.add_patch({"path": "eval.py", "old": "accuracy())", "new": "99.0)", "action": "gate", "category": "evaluation"})
        with self.assertRaisesRegex(RuntimeError, "no approval"):
            runs.attempt(case, self.docker())

    def test_changed_claim_is_caught(self):
        case = self.open("auto")
        runs.attempt(case, self.docker())
        case._write("claim", {**case.claim(), "value": "10.00"})
        with self.assertRaisesRegex(RuntimeError, "changed after it was frozen"):
            runs.verify(case, self.docker())

    def test_failing_run_fails_even_when_it_prints_the_number(self):
        case = self.open("auto")
        runs.attempt(case, self.docker())
        self.assertEqual(runs.verify(case, self.docker(code=1))["verdict"], "failed")

    def test_check_needs_a_successful_attempt_of_the_same_state(self):
        case = self.open("auto")
        with self.assertRaisesRegex(RuntimeError, "successful attempt"):
            runs.verify(case, self.docker())
        runs.attempt(case, self.docker())
        runs.propose_environment(case, {"pip": ["numpy"]})
        with self.assertRaisesRegex(RuntimeError, "successful attempt"):
            runs.verify(case, self.docker())

    @unittest.skipIf(os.name == "nt", "file locks work differently on Windows; the harness runs in WSL")
    def test_nothing_changes_while_an_attempt_runs(self):
        case = self.open("auto")

        def execute(args, timeout_s, log, name=None):
            for step in (lambda: runs.attempt(case), lambda: runs.propose_environment(case, {"pip": ["x"]})):
                with self.assertRaisesRegex(RuntimeError, "still running"):
                    step()
            case.make_current()
            with mock.patch.dict(os.environ, {"REPRO_HOME": str(self.home)}):
                self.assertEqual(tools.call("brief", {})["next"], "wait")
                self.assertIn("Call repro_status", tools.call("gate", {"action": "attempt"})["problems"][0])
                asked.append(others.submit(tools.call, "brief", {"wait": True}))
                time.sleep(1.5)
            self.assertFalse(asked[0].done())
            return container.Result(0, "score 92.60\n")

        asked = []
        with ThreadPoolExecutor(1) as others:
            self.assertEqual(runs.attempt(case, execute)["status"], "ok")
            self.assertEqual(asked[0].result(timeout=20)["next"], "verify")

    def test_same_state_is_not_run_twice_and_attempts_are_limited(self):
        case = self.open("auto")
        for number in range(runs.MAX_ATTEMPTS):
            runs.propose_environment(case, {"pip": [f"numpy=={number}"]})
            self.assertEqual(runs.attempt(case, self.docker(code=1))["number"], number + 1)
            with self.assertRaisesRegex(RuntimeError, "nothing has changed|closed: failed"):
                runs.attempt(case, self.docker())
        self.assertEqual(case.result()["reason"], "no clean run after 6 attempts and 0 s")
        reports.write(case, "It never ran.")
        case.make_current()
        with mock.patch.dict(os.environ, {"REPRO_HOME": str(self.home)}):
            told = tools.call("brief", {})
        self.assertEqual(told["must_say"], ["Failed", "no clean run after 6 attempts and 0 s"])
        self.assertTrue(all(part.lower() in told["do"].lower() for part in told["must_say"]))

    def test_a_variable_of_the_papers_own_code_gets_a_folder_of_the_repo(self):
        (self.source / "eval.py").write_text("import os\nprint(os.environ['DATAPATH'], os.getenv('LD_X'))\n")
        (self.source / "set_env.sh").write_text('export DATAPATH="$PWD/data"\n')
        for args in (("add", "."), ("-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "-m", "y")):
            subprocess.run(["git", *args], cwd=self.source, check=True, capture_output=True)
        self.commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=self.source, check=True, capture_output=True, text=True).stdout.strip()
        case = self.open("auto")
        hint = runs.related(case, {"path": "eval.py", "line": 2, "code": "print(os.environ['DATAPATH'], 1)"})
        self.assertIn('set_env.sh has: export DATAPATH="$PWD/data"', hint[0])
        for bad in ({"DATAPATH": "/etc"}, {"DATAPATH": "/work/../etc"}, {"DATAPATH": "$(id)"}, {"LD_X": "/work"}, {"HTTPS_PROXY": "/work"}, {"OTHER": "/work/data"}, {"PATH": "/work"}):
            self.assertEqual(runs.propose_environment(case, {"env": bad})["status"], "rejected", bad)
        self.assertEqual(runs.propose_environment(case, {"env": {"DATAPATH": "/work/data"}})["status"], "accepted")
        self.assertIn('ENV DATAPATH="/work/data"', envspec.dockerfile(case.environment()))
        for change, expected in (({"OMP_NUM_THREADS": "1"}, {"DATAPATH": "/work/data", "OMP_NUM_THREADS": "1"}), ({"DATAPATH": ""}, {"OMP_NUM_THREADS": "1"})):
            self.assertEqual(runs.propose_environment(case, {"env": change})["status"], "accepted")
            self.assertEqual(case.environment()["env"], expected)
        self.assertEqual(runs.propose_environment(case, {"env": {}, "pip": ["numpy"]})["status"], "accepted")
        self.assertEqual(case.environment()["env"], {"OMP_NUM_THREADS": "1"})

    def test_failed_installs_have_their_own_limit(self):
        case = self.open("auto")
        failed = container.Result(1, "ERROR: No matching distribution", runs.INSTALL_FAILED)
        for number in range(runs.MAX_ATTEMPTS - 1):
            runs.propose_environment(case, {"pip": [f"numpy=={number}"]})
            with mock.patch.object(container, "build", lambda *_: ("tag", failed)):
                runs.attempt(case, self.docker())
            self.assertIn("No matching distribution", runs.propose_environment(case, {"pip": [f"numpy=={number}"]})["problems"][0])
        for number in range(runs.MAX_ATTEMPTS):
            self.assertIsNone(case.result())
            runs.propose_environment(case, {"pip": [f"scipy=={number}"]})
            runs.attempt(case, self.docker(code=1))
        self.assertIn("no clean run after 11 attempts", case.result()["reason"])

    def test_experiment_gets_the_measured_gpu(self):
        card = gpu.Gpu(1, "GPU-b", "card", 8188, 7900, "600", 8.9)
        idle = mock.Mock(loaded=lambda: [])
        with (mock.patch.object(gpu, "detect", lambda: [card]),
              mock.patch.object(gpu.wait_for_free, "__defaults__", (1, 0, lambda: [card], None, lambda: 0))):
            runs.attempt(self.open("auto", needs={"vram_mib": 1500}), self.docker(), idle)
        args = self.calls[-1][0]
        self.assertEqual(args[args.index("--gpus") + 1], "device=GPU-b")

    @unittest.skipIf(os.name == "nt", "links need extra rights on Windows; the harness runs in WSL")
    def test_dataset_folder_points_into_the_cache(self):
        case = self.open(cache_dirs=["data"])
        with tempfile.TemporaryDirectory() as folder:
            work = runs.checkout(case, Path(folder) / "repo")
            self.assertEqual(os.readlink(work / "data"), "/cache/data")


class Imports(unittest.TestCase):
    def test_follows_the_repos_own_modules(self):
        with tempfile.TemporaryDirectory() as folder:
            repo = Path(folder)
            for name, text in {"pkg/train.py": "import os, numpy as np\nfrom pkg.model import Net\nimport helper\n",
                               "pkg/__init__.py": "from .model import Net\n", "pkg/model.py": "import torch.nn as nn\nfrom . import layers\n",
                               "pkg/layers.py": "from scipy.sparse import eye\nimport sklearn\ntry:\n    import triton\nexcept ImportError:\n    pass\n"
                                                "def f():\n    import tensorflow\n", "pkg/helper.py": "import tqdm\n",
                               "unused.py": "import cv2\n", "old.py": "print 'python 2'\n"}.items():
                (repo / name).parent.mkdir(exist_ok=True)
                (repo / name).write_text(text)
            self.assertEqual(imports.outside(repo, "cd pkg && PYTHONPATH=.. python train.py --seed 0"), ["numpy", "scikit-learn", "scipy", "torch", "tqdm"])
            self.assertEqual(imports.outside(repo, "python old.py"), [])


class Report(unittest.TestCase):
    def test_picks_the_line_that_explains_a_failure(self):
        for output, line in (
                ("ERROR: Cannot install a and b\nThe conflict is caused by:\nERROR: No match\n", "ERROR: Cannot install a and b"),
                ("E: Unable to locate package x\n", "E: Unable to locate package x"),
                ("ValueError: first\nTraceback\n  File x\ntorch.cuda.OutOfMemoryError: full\n", "torch.cuda.OutOfMemoryError: full"),
                ("ImportError: no widgets\nException ignored in: <f>\nTraceback\nAttributeError: disp\n", "ImportError: no widgets"),
                ("Killed\n", "Killed"), ("", "no output")):
            self.assertEqual(reports.error_line(output), line)

    def test_a_failed_build_is_reported_by_its_cause(self):
        output = ("  error: subprocess-exited-with-error\n      ERROR: No matching distribution found for flit_core\n"
                  "error: subprocess-exited-with-error\n")
        self.assertEqual(reports.error_line(output), "ERROR: No matching distribution found for flit_core")
        self.assertEqual(reports.error_line("error: subprocess-exited-with-error\n"), "error: subprocess-exited-with-error")

    def test_a_failed_install_shows_what_pip_said_and_not_our_dockerfile(self):
        output = ("#6 1.2 Collecting x\n#6 1.3 ERROR: Cannot install a\n#6 1.3 \n#6 1.3   a needs c\n#6 1.4 [notice] new pip\n"
                  "#6 ERROR: process \"pip\" failed\n > [3/4] RUN pip\n1.3 ERROR: x\nDockerfile:3\n  3 | >>> RUN pip install a\n")
        self.assertEqual(reports.install_errors(output), "ERROR: Cannot install a\n  a needs c")
        self.assertEqual(reports.install_errors("no route to host"), "no route to host")

    def test_a_failed_build_names_the_package_and_what_helps(self):
        output = ("#6 1.7 Collecting numpy\n#6 3.1 Collecting pyyaml==5.4.1\n#6 3.2   Downloading PyYAML-5.4.1.tar.gz (175 kB)\n"
                  "#6 6.4   error: subprocess-exited-with-error\n#6 6.4       AttributeError: 'build_ext' object has no attribute 'cython_sources'\n")
        told = reports.install_errors(output)
        self.assertEqual(reports.error_line(told), "pip could not build pyyaml==5.4.1, and there is no ready-made file of it for this Python")
        self.assertIn("Choose another version of it, or an older Python", reports.error_chain(told)[0])
        self.assertIn("cython_sources", reports.error_chain(told)[1])
        for missing in ("error: command 'gcc' failed: No such file or directory", "unable to execute 'x86_64-linux-gnu-gcc': No such file or directory",
                        "No CMAKE_CXX_COMPILER could be found."):
            # Wheels are built after everything has been collected, so the last package collected is not the one.
            output = ("#6 1.0 Collecting a\n#6 2.0 Collecting b\n#6 3.0   Building wheel for a (setup.py): finished with status 'error'\n"
                      f"#6 3.1   error: subprocess-exited-with-error\n#6 3.2       {missing}\n")
            first = reports.install_errors(output).splitlines()[0]
            self.assertTrue(first.startswith("pip could not build a, ") and "build-essential" in first, first)

    def test_a_failed_build_says_which_versions_need_none(self):
        def ask(url):
            made = {"https://pypi.org/pypi/pyyaml/json": {
                        "5.4.1": ["PyYAML-5.4.1.tar.gz", "PyYAML-5.4.1-cp39-cp39-manylinux1_x86_64.whl", "PyYAML-5.4.1-cp39-cp39-win_amd64.whl"],
                        "6.0rc1": ["PyYAML-6.0rc1-cp311-cp311-manylinux1_x86_64.whl"], "5.10": ["PyYAML-5.10-cp311-cp311-musllinux_1_1_x86_64.whl"],
                        "6.0.1": ["PyYAML-6.0.1-cp311-cp311-manylinux_2_17_x86_64.manylinux2014_x86_64.whl"], "6.0.10": ["pyyaml-6.0.10-cp310-abi3-manylinux_2_17_x86_64.whl"],
                        "6.0.9": ["pyyaml-6.0.9-py3-none-any.whl"]},
                    "https://pypi.org/pypi/torch-scatter/json": {"2.1.2": ["torch_scatter-2.1.2.tar.gz"]}}.get(url)
            if made is None:
                raise ConnectionError(url)
            return json.dumps({"releases": {version: [{"filename": file} for file in files] for version, files in made.items()}})
        with mock.patch.object(pypi.platform, "machine", lambda: "x86_64"):
            self.assertEqual(pypi.ready_made("pyyaml", "5.4.1", "3.11", ask), "For Python 3.11, the closest ready-made version is pyyaml==6.0.1, and the newest is "
                             "6.0.10. pyyaml==5.4.1 itself is ready-made for Python 3.9")
            self.assertEqual(pypi.ready_made("pyyaml", "7.0", "3.11", ask), "For Python 3.11, the closest ready-made version is pyyaml==6.0.10")
            self.assertEqual(pypi.ready_made("torch-scatter", "2.1.2", "3.11", ask), "No version of torch-scatter is ready-made for Python 3.11")
        for package in ("no-such-package", "x/../y", ""):
            self.assertEqual(pypi.ready_made(package, "1.0", "3.11", ask), "")
        output = ("#6 1.0 Collecting numpy==1.16.4\n#6 1.1   Using cached numpy-1.16.4.zip (5.1 MB)\n#6 1.2 Collecting torch_scatter\n"
                  "#6 1.3   Downloading https://x.org/a/torch_scatter-2.1.2.tar.gz (108 kB)\n#6 2.0   Building wheel for numpy (setup.py): finished with status 'error'\n"
                  "#6 2.1   error: subprocess-exited-with-error\n#6 3.0   Building wheel for torch_scatter (setup.py): finished with status 'error'\n")
        told = reports.install_errors(output, lambda package, version: f"Take another {package} than {version}").splitlines()
        self.assertEqual([line.split(". ")[1] for line in told[:2]], ["Take another numpy than 1.16.4", "Take another torch-scatter than 2.1.2"])
        self.assertEqual(len(reports.error_chain("\n".join(told))), 2)

    def test_keeps_the_cause_of_a_chained_error(self):
        output = "OSError: libnvrtc.so.13: not found\n\nThe above exception was the direct cause\n" + "  File x\n" * 900 + "OSError: no y.so\n"
        self.assertEqual(reports.error_chain(output), ["OSError: libnvrtc.so.13: not found", "OSError: no y.so"])
        output = "RuntimeError: Could not load x. Likely causes:\n     1. FFmpeg is not installed\n  File y\n"
        output += "".join(f"OSError: libavutil.so.{n}: not found\nOSError: no core{n}\n" for n in range(9, 4, -1))
        self.assertEqual(reports.error_chain(output), ["RuntimeError: Could not load x. Likely causes: 1. FFmpeg is not installed",
                                                       "OSError: libavutil.so.9: not found", "OSError: no core9", "OSError: no core5"])


class ToolSetup(Setup):
    """The same entry point the plugin uses."""

    def setUp(self):
        super().setUp()
        for patch in (mock.patch.dict(os.environ, {"REPRO_HOME": str(self.home)}), mock.patch.object(gpu, "detect", lambda: []),
                      mock.patch.object(imports, "outside", lambda *_: [])):
            patch.start()
            self.addCleanup(patch.stop)

    def current(self, mode="auto", **changes):
        case = self.open(mode, **changes)
        case.make_current()
        return case

    def next(self):
        return tools.call("brief", {})["next"]


class Tools(ToolSetup, unittest.TestCase):
    """What the agents see."""

    def test_status_names_the_next_step_at_every_point(self):
        case = self.current()
        self.assertEqual(self.next(), "attempt")
        runs.attempt(case, self.docker(code=1, output="ImportError: x\n"))
        self.assertEqual(self.next(), "fixer")
        self.assertIn("ImportError", tools.call("status", {})["last_attempt"]["output_end"])
        self.assertEqual(tools.call("submit_environment", {"pip": ["numpy"]})["status"], "accepted")
        self.assertEqual((self.next(), case.environment()["python"]), ("attempt", "3.11"))
        runs.attempt(case, self.docker())
        self.assertEqual(self.next(), "verify")
        runs.verify(case, self.docker())
        self.assertEqual(self.next(), "report")
        self.assertEqual(tools.call("submit_report", {"text": "It missed by 7 points."})["status"], "rejected")
        self.assertEqual(tools.call("submit_report", {"text": "One package was too old."})["status"], "saved")
        self.assertEqual(self.next(), "done")
        report = (case.notes / "report.md").read_text(encoding="utf-8")
        self.assertIn("# toy: Reproduced", report)
        self.assertIn("Python 3.11: numpy==1.26.4", report)
        self.assertIn("was confirmed", tools.call("status", {})["result"]["meaning"])
        self.assertIn("2. Attempt 1 failed: ImportError: x\n3. Environment changed: numpy<2 to numpy, removed torch==2.8.0\n"
                      "4. Attempt 2 ran cleanly", report)

    def test_problems_come_back_as_data(self):
        self.assertIn("no case", tools.call("status", {})["problems"][0])
        self.current()
        for name, params in (("read", {"path": "../../etc/passwd"}), ("read", {"wrong": 1}), ("verify", {}), ("search", {"text": " "})):
            self.assertEqual(tools.call(name, params)["status"], "error", name)
        self.assertEqual(tools.call("start", {"paper": "../x", "mode": "auto"})["status"], "rejected")

    def test_reading_is_bounded(self):
        self.current()
        self.assertEqual(tools.call("read", {})["files"], ["eval.py"])
        self.assertIn('{"path": "eval.py"}', tools.call("read", {})["do"])
        self.assertEqual(tools.call("read", {"path": "eval.py", "start_line": 5})["text"].splitlines()[0], "def main():")
        self.assertEqual(tools.call("search", {"text": "ACCURACY"})["matches"][0], "eval.py:1: from old.place import accuracy")
        self.assertEqual(tools.call("search", {"text": r"old\.place"})["matches"][0], "eval.py:1: from old.place import accuracy")
        self.assertIn("exact text", tools.call("search", {"text": "old.*accuracy"})["note"])

    def test_parallel_reads_do_not_collide(self):
        self.current()
        with ThreadPoolExecutor(6) as pool:
            got = list(pool.map(lambda _: tools.call("read", {"path": "eval.py"}), range(6)))
        self.assertEqual([g.get("problems") for g in got], [None] * 6)


class Steering(ToolSetup, unittest.TestCase):
    """How the harness keeps a small model on track."""

    def test_every_agent_is_told_the_title(self):
        self.current(title="A Paper")
        self.assertEqual([tools.call(name, {})["paper"] for name in ("brief", "status")], ["A Paper"] * 2)
        for path in tools.DEMOS.glob("*.json"):
            self.assertTrue(json.loads(path.read_text(encoding="utf-8")).get("title"), path.name)

    def test_a_clean_run_is_not_called_a_result(self):
        case = self.current()
        runs.attempt(case, self.docker())
        self.assertIn("no result is confirmed yet", tools.call("brief", {})["do"])

    def test_the_lead_is_told_what_to_do_but_not_what_broke(self):
        case = self.current()
        runs.attempt(case, self.docker(code=1, output="ImportError: x\n"))
        told = tools.call("brief", {})
        self.assertIn('agentId "fixer"', told["do"])
        self.assertNotIn("ImportError", json.dumps(told))

    def test_an_agent_that_is_done_is_told_so_and_no_longer_sees_the_error(self):
        case = self.current()
        self.assertIn("part is done", tools.call("status", {})["do"])
        runs.attempt(case, self.docker(code=1, output="ImportError: x\n"))
        self.assertIn("Submit one fix", tools.call("status", {})["do"])
        self.assertIn("part is done", tools.call("submit_environment", {"pip": ["numpy"]})["do"])
        self.assertNotIn("ImportError", json.dumps(tools.call("status", {})))

    def test_a_refused_edit_is_never_told_as_made(self):
        case = self.current()
        runs.attempt(case, self.docker(code=1, output="ImportError: x\n"))
        got = tools.call("submit_edit", {"path": "eval.py", "old": "accuracy())", "new": "accuracy() + 1)"})
        self.assertIn("Nothing was changed", got["do"])
        seen = tools.call("status", {})
        self.assertIn("not applied", seen["history"][-1])
        self.assertEqual((seen["applied_edits"], "+ print('score', accuracy() + 1)" in seen["refused_edit"]), ([], True))
        tools.call("submit_report", {"text": "An import failed."})
        self.assertIn("The paper's code was not changed. An edit to eval.py was proposed, but refused", tools.call("brief", {})["result"]["code"])

    def test_the_report_lists_system_packages(self):
        case = self.current()
        tools.call("submit_environment", {"apt": ["ffmpeg"]})
        runs.attempt(case, self.docker())
        runs.verify(case, self.docker())
        tools.call("submit_report", {"text": "A program was missing."})
        self.assertIn("| System packages | ffmpeg |", (case.notes / "report.md").read_text(encoding="utf-8"))

    def test_going_back_to_an_environment_that_failed_is_refused_with_its_error(self):
        case = self.current()
        tools.call("submit_environment", {"pip": ["numpy", "scipy"]})
        runs.attempt(case, self.docker(code=1, output="ImportError: need y\n"))
        tools.call("submit_environment", {"apt": ["wrong"]})
        runs.attempt(case, self.docker(code=1, output="E: Unable to locate package wrong\n"))
        got = tools.call("submit_environment", {"apt": [], "pip": ["scipy", "numpy"]})
        self.assertIn("attempt 1 failed: ImportError: need y", got["problems"][0])
        self.assertEqual(tools.call("submit_environment", {"apt": [], "pip": ["y"]})["status"], "accepted")

    def test_a_failed_install_can_only_be_fixed_in_the_environment(self):
        case, edit = self.current(), {"path": "eval.py", "old": "accuracy", "new": "x"}

        def build(output):
            with mock.patch.object(container, "build", lambda *_: ("tag", container.Result(1, output))):
                return runs.attempt(case, self.docker())["problem"]
        self.assertEqual(build("No matching distribution"), runs.INSTALL_FAILED)
        self.assertEqual(tools.call("submit_edit", edit)["status"], "rejected")
        self.assertIsNone(case.result())
        self.assertEqual((self.next(), case.environment()), ("fixer", SPEC))
        tools.call("submit_environment", {"pip": ["numpy"]})
        self.assertEqual(build("Temporary failure in name resolution"), runs.NETWORK_FAILED)
        self.assertEqual(self.next(), "attempt")
        self.assertEqual(runs.attempt(case, self.docker())["status"], "ok")
        self.assertIn("never used", tools.call("submit_edit", {**edit, "path": "sub/requirements-dev.txt"})["problems"][0])
        self.assertIn("no such file", tools.call("submit_edit", {**edit, "path": "x.py"})["problems"][0])

    def test_a_missing_import_is_pointed_out_once(self):
        case = self.current()
        with mock.patch.object(imports, "outside", lambda *_: ["numpy", "opencv-python-headless", "scikit-learn"]):
            for pip, status in ((["numpy"], "rejected"), (["numpy>=1.20"], "accepted"), (["torch"], "rejected"),
                                (["NumPy", "opencv-python", "scikit_learn==1.5"], "accepted")):
                self.assertEqual(tools.call("submit_environment", {"pip": pip})["status"], status, pip)
            self.assertEqual(tools.call("submit_environment", {"python": "3.12"})["status"], "accepted")
        self.assertEqual(case.environment()["pip"][0], "NumPy")

    def test_gate_is_shown_once_and_never_in_auto_mode(self):
        self.current("step")
        shown = tools.call("gate", {"action": "attempt"})
        self.assertIn("python eval.py", shown["text"])
        tools.call("decide", {"hash": shown["hash"], "decision": "allow"})
        self.assertIsNone(tools.call("gate", {"action": "attempt"}))
        self.current("auto")
        self.assertIsNone(tools.call("gate", {"action": "attempt"}))

    def test_a_person_is_not_asked_about_a_step_that_cannot_run(self):
        case = self.current("step")
        self.assertIsNone(tools.call("gate", {"action": "verify"}))
        self.assertIn("successful attempt", tools.call("verify", {})["problems"][0])
        self.assertIsNone(case.result())

    def test_the_lead_explains_once_that_a_question_could_not_be_shown(self):
        self.current("step")
        tools.call("decide", {"hash": tools.call("gate", {"action": "attempt"})["hash"], "decision": "cancelled"})
        self.assertIn("could not be shown", tools.call("brief", {})["do"])
        self.assertEqual(tools.call("brief", {})["do"], "Call repro_attempt.")
        self.assertIsNotNone(tools.call("gate", {"action": "attempt"}))

    def test_starting_another_paper_does_not_drop_a_case_quietly(self):
        case = self.current()
        self.assertEqual(tools.call("start", {"paper": "slicegpt-6b7", "mode": "auto"})["next"], "report")
        self.assertIn("abandoned", case.result()["reason"])
        self.assertEqual(Case.current().result()["verdict"], "not_attempted")


class Crash(ToolSetup, unittest.TestCase):
    OUTPUT = ('Traceback (most recent call last):\n  File "/work/eval.py", line 6, in main\n    print(\'score\', accuracy())\n'
              "KeyError: 'x'\n")

    def test_the_fixer_is_told_the_line_unless_a_package_raised_the_error(self):
        deeper = self.OUTPUT.replace("KeyError", '  File "/usr/local/lib/python3.12/site-packages/numpy/core.py", line 3, in f\n    1\nKeyError')
        python = self.OUTPUT.replace("KeyError", '  File "/usr/local/lib/python3.12/json/decoder.py", line 3, in f\n    1\nKeyError')
        for output, expected in ((self.OUTPUT, "eval.py line 6: print('score', accuracy())"), (deeper, "the installed package numpy, "), (python, "")):
            case = self.current()
            runs.attempt(case, self.docker(code=1, output=output))
            got = tools.call("status", {})["last_attempt"].get("failed_at", "")
            self.assertTrue(got.startswith(expected) and bool(got) == bool(expected), got)
            case.close({"verdict": "failed", "reason": "next"})

    def test_the_fixer_sees_the_default_and_the_next_crash(self):
        text = ("p.add_argument('--start-epoch', default=0)\nargs.start_epoch = saved['epoch']\nprint(saved['epoch'])\n"
                "save({'epoch': epoch})\nrestart_epochs = 1\n")
        (self.source / "eval.py").write_text(text)
        subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qam", "y"], cwd=self.source, check=True)
        self.commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=self.source, capture_output=True, text=True).stdout.strip()
        case = self.current()
        runs.attempt(case, self.docker(code=1, output='  File "/work/eval.py", line 2, in <module>\n    args.start_epoch = saved[\'epoch\']\n'
                                                      "KeyError: 'epoch'\n"))
        self.assertEqual(tools.call("status", {})["last_attempt"]["also"], [
            "line 1 gives start_epoch the value 0 when nothing else sets it: p.add_argument('--start-epoch', default=0)",
            "line 3 reads saved['epoch'] too, so it would crash next: print(saved['epoch'])"])
        for old, new, status, message in (
                ("args.start_epoch = saved['epoch']", "args.start_epoch = saved.get('epoch', 0)", "rejected", "line 3 reads saved['epoch'] too"),
                ("args.start_epoch = saved['epoch']", "saved.setdefault('epoch', 0)\nargs.start_epoch = saved['epoch']", "refused", None)):
            got = runs.propose_edit(case, "eval.py", old, new)
            self.assertEqual(got["status"], status, got)
            self.assertIn(message or "", str(got.get("problems")))

    def test_an_edit_that_is_too_long_is_told_which_lines_matter(self):
        others = [f"value_{n} = load('{'x' * 60}')" for n in range(5)]
        (self.source / "eval.py").write_text("\n".join(["start = saved['epoch']", *others, "print(saved['epoch'])"]) + "\n")
        subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qam", "y"], cwd=self.source, check=True)
        self.commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=self.source, capture_output=True, text=True).stdout.strip()
        case = self.current("step")
        runs.decide(case, case.gate("attempt")["hash"], "allow")
        runs.attempt(case, self.docker(code=1, output='  File "/work/eval.py", line 1, in <module>\n    start = saved[\'epoch\']\nKeyError: \'epoch\'\n'))
        old = "\n".join(["start = saved['epoch']", *others, "print(saved['epoch'])"])
        got = runs.propose_edit(case, "eval.py", old, old.replace("saved['epoch']", "saved.get('epoch')").replace("x" * 60, "y" * 60))
        self.assertIn("stopped at line 1: start = saved['epoch'], and line 7 reads saved['epoch'] too: print(saved['epoch']). Copy every other line",
                      got["problems"][0])
        self.assertNotIn("edit proposed", [e["event"] for e in case.events()])  # The report would list it, though nobody was asked.
        self.assertEqual(runs.propose_edit(case, "eval.py", old, old.replace("saved['epoch']", "saved.get('epoch')"))["status"], "waiting")

    def test_an_edit_somewhere_else_is_sent_back_once(self):
        case = self.current()
        runs.attempt(case, self.docker(code=1, output=self.OUTPUT))
        elsewhere = ("eval.py", "import numpy as np\n", "import numpy as np\nx = 1\n")
        got = runs.propose_edit(case, *elsewhere)
        self.assertEqual(got["status"], "rejected")
        self.assertIn("stopped at eval.py line 6", got["problems"][0])
        self.assertEqual(case.result(), None)
        self.assertEqual(runs.propose_edit(case, *elsewhere)["status"], "refused")

    def test_a_call_over_several_lines_counts_as_one_place(self):
        text = "def load(path):\n    return data(\n        path,\n        fix())\n\nif (a and\n        b):\n    x = 1; y = 2\n"
        for line, lines in ((1, [1]), (2, [2, 3, 4]), (4, [2, 3, 4]), (6, [6, 7]), (8, [8]), (5, [5])):
            self.assertEqual(list(guard.statement(text, line)), lines, line)
        self.assertEqual(list(guard.statement("def (", 3)), [3])
        for new, hit in (("a(\n    b,\n    c=c)", True), ("a(\n    b,\n    d,\n    c)", True), ("x = 1\na(\n    b,\n    c)", False), ("a(\n    b,\n    c)\nx = 1", False)):
            self.assertIs(guard.touches("a(\n    b,\n    c)", new, 5, range(5, 8)), hit, new)

        call = "y = f(a, [1,\n  2], k=g(3))\n"
        for new, lost in (("y = f(a, k=g(3))\n", ["[1,\n  2]", "2"][:1]), ("y = f(a, [1, 2], j=g(3))\n", []), ("y = f(a, [1, 2])\n", ["g(3)", "3"]), ("y = f(\n", ["a", "[1,\n  2]", "g(3)", "3"])):
            self.assertEqual(guard.left_out(call, 1, call, new), lost, new)

        (self.source / "eval.py").write_text("import numpy as np\nfrom lib import data\nprint('score', data(\n    'x',\n    fix()))\n")
        subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qam", "y"], cwd=self.source, check=True)
        self.commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=self.source, capture_output=True, text=True).stdout.strip()
        case = self.current("step")
        runs.decide(case, case.gate("attempt")["hash"], "allow")
        runs.attempt(case, self.docker(code=1, output='  File "/work/eval.py", line 3, in <module>\n    print(\'score\', data(\n  File "/usr/lib/python3.12/site-packages/lib/data.py", '
                                                      "line 9, in data\n    split.lower()\nAttributeError: no attribute 'lower'\n"))
        with mock.patch.object(container, "takes", lambda tag, places: f"asked about {places}"):
            last = tools.call("status", {})["last_attempt"]
        self.assertEqual(last["called_from"], "eval.py line 3 to 5:\nprint('score', data(\n    'x',\n    fix()))")
        self.assertEqual(last["takes"], "asked about [('/usr/lib/python3.12/site-packages/lib/data.py', 9)]")
        self.assertIn("the installed package lib, ", last["failed_at"])
        self.assertIn("correct that call", last["failed_at"])
        self.assertNotIn("takes", tools.call("status", {})["last_attempt"])  # Docker did not answer.
        with mock.patch.object(container, "takes", lambda *_: "data(x, split='public', transform=None)"):
            got = runs.propose_edit(case, "eval.py", "    'x',\n    fix()))", "    'x'))")
        self.assertEqual((got["status"], got["problems"]), ("rejected", ["this edit leaves out fix(), so the paper's code would compute something else"]))
        self.assertIn("as in name=fix(). The installed version is data(x, split='public', transform=None).", got["do"])
        self.assertEqual(runs.propose_edit(case, "eval.py", "    fix()))", "    transform=fix()))")["status"], "waiting")
        self.assertIn("AttributeError: no attribute 'lower' (eval.py line 3)\n", case.gate("attempt")["text"])

    def test_what_an_installed_function_takes(self):
        file = self.source / "lib.py"
        file.write_text("def wrap(*args, **kw):\n    return data(*args)\n\nclass Data:\n    def __init__(self, root, split='public', *, transform=None):\n        split.lower()\n")
        for lines, said in (((2, 6), "lib.py: __init__(self, root, split='public', *, transform=None)"), ((2,), ""), ((4,), "")):
            done = subprocess.run([sys.executable, "-c", container.TAKES, *(x for n in lines for x in (str(file), str(n)))], capture_output=True, text=True)
            self.assertEqual((done.returncode, done.stdout.strip().removeprefix(f"{file.parent}/")), (0, said), done.stderr)

    def test_packages_that_fit_already_are_not_installed_again(self):
        case = self.current()
        case.set_environment({"python": "3.11", "pip": ["torch", "lib", "old<2"]})
        runs.attempt(case, self.docker(code=1, output=self.OUTPUT))
        with mock.patch.object(container, "met", lambda tag, rules: ["lib 2.7.0"] if rules == ["lib>=2.4"] else ["old 1.5"] if rules == ["old>=1"] else []):
            got = runs.propose_environment(case, {"pip": ["old<2", "torch", "lib>=2.4"]})
            self.assertEqual(got["status"], "rejected")
            self.assertIn("lib 2.7.0 is installed already and fits lib>=2.4", got["problems"][0])
            for other in ({"pip": ["torch", "lib>=2.4"]}, {"pip": ["torch", "lib", "old>=1"]}, {"pip": ["torch", "lib==1.5", "old<2"]}, {"pip": ["torch", "lib>=2.4", "old<2"], "python": "3.10"}):
                self.assertIsNone(runs._changes_nothing(case, {**case.environment(), **other}), other)

    def test_a_crash_in_a_package_or_in_a_file_that_the_run_wrote(self):
        for last_frame in ('  File "/usr/lib/numpy/core.py", line 3, in f\n    return 1\n', '  File "/work/made.py", line 1, in f\n    x = 1\n'):
            case = self.current()
            runs.attempt(case, self.docker(code=1, output=self.OUTPUT.replace("KeyError", last_frame + "KeyError")))
            self.assertIn("output_end", tools.call("status", {})["last_attempt"])
            self.assertEqual(runs.propose_edit(case, "eval.py", "import numpy as np\n", "import numpy as np\nx = 1\n")["status"], "rejected")
            case.close({"verdict": "failed", "reason": "next"})

    def test_the_question_says_which_error_an_edit_is_meant_to_fix(self):
        for old, new, expected in (
                ("accuracy())", "round(accuracy(), 2))", "KeyError: 'x' (eval.py line 6)\neval.py ("),
                ("import numpy as np\n", "import numpy as np\nx = 1\n", "KeyError: 'x' (eval.py line 6, which this edit does not change)\neval.py ("),
                ("accuracy())", f"round(accuracy(), 2))  # {'x' * 380}", "eval.py (")):
            case = self.current("step")
            runs.decide(case, case.gate("attempt")["hash"], "allow")
            runs.attempt(case, self.docker(code=1, output=self.OUTPUT))
            got = [runs.propose_edit(case, "eval.py", old, new) for _ in range(2 if "import" in old else 1)]
            self.assertEqual(got[-1]["status"], "waiting", got)
            shown = case.gate("attempt")
            self.assertTrue(shown["text"].startswith(expected), shown["text"])
            self.assertLessEqual(len(shown["shown"]), cases.MAX_TEXT)
            self.assertIn(new.strip().splitlines()[-1], shown["text"])
            case.close({"verdict": "failed", "reason": "next"})

    def test_after_a_no_the_fixer_looks_for_another_edit(self):
        case = self.current("step")
        runs.decide(case, case.gate("attempt")["hash"], "allow")
        runs.attempt(case, self.docker(code=1, output=self.OUTPUT))
        self.assertTrue(tools.call("brief", {})["do"].startswith("Call sessions_spawn"))
        self.assertNotIn("refused_by_the_user", tools.call("status", {}))
        runs.propose_edit(case, "eval.py", "accuracy())", "round(accuracy(), 2))")
        runs.decide(case, case.gate("attempt")["hash"], "deny")
        self.assertRegex(tools.call("brief", {})["do"], "^The user does not want that edit.*Do not ask the user.*sessions_spawn.*fixer")
        seen = tools.call("status", {})
        self.assertIn("+ print('score', round(accuracy(), 2))", seen["refused_by_the_user"][0])
        self.assertIn("different fix", seen["do"])
        again = runs.propose_edit(case, "eval.py", "    print('score', accuracy())", "    print('score', round(accuracy(), 2))")  # the same, cut out differently
        self.assertIn("already refused exactly this edit", again["problems"][0])
        runs.propose_edit(case, "eval.py", "accuracy())", "round(accuracy(), 3))")
        self.assertEqual(tools.call("brief", {})["do"], "Call repro_attempt.")
        self.assertIn("round(accuracy(), 3)", case.gate("attempt")["text"])

    def test_an_edit_of_that_line_is_judged_at_once(self):
        case = self.current()
        runs.attempt(case, self.docker(code=1, output=self.OUTPUT))
        self.assertEqual(runs.propose_edit(case, "eval.py", "accuracy())", "round(accuracy(), 2))")["status"], "refused")


class Repos(Setup, unittest.TestCase):
    def setUp(self):
        super().setUp()
        self.kept = self.home / "repos" / f"{self.commit}.git"
        runs._mirror(str(self.source), self.commit, self.kept)

    def test_a_repo_is_downloaded_once(self):
        case = Case.create(claim(commit=self.commit), "auto", self.home)  # its address does not exist
        self.assertEqual((runs.checkout(case, self.home / "out") / "eval.py").read_text(), EVAL)
        self.assertEqual([p.name for p in self.kept.parent.iterdir()], [self.kept.name])

    def test_a_kept_repo_that_was_changed_is_not_used(self):
        blob = subprocess.run(["git", "rev-parse", f"{self.commit}:eval.py"], cwd=self.source, capture_output=True, text=True).stdout.strip()
        stored = self.kept / "objects" / blob[:2] / blob[2:]
        self.assertTrue(stored.exists())
        stored.chmod(0o644)
        text = EVAL.replace("accuracy()", "92.60").encode()
        stored.write_bytes(zlib.compress(b"blob %d\0" % len(text) + text))
        with self.assertRaises(RuntimeError):
            runs.fetch(Case.create(claim(commit=self.commit), "auto", self.home))


class Watch(ToolSetup, unittest.TestCase):
    def test_it_shows_the_steps_and_what_goes_on_now(self):
        case, seen = self.current(), []

        def execute(args, timeout_s, log, name=None):
            log.write_text("Epoch 1\n\x1b[31mEpoch 2\rEpoch 3 \x1b]0;title\x07\n\n")
            seen.append(watch.look(case))
            return container.Result(0, "score 92.60\n")

        self.assertEqual(watch.look(case)[1], "Next: a run of the paper's code")
        runs.attempt(case, execute)
        self.assertRegex(seen[0][1], r"^Attempt 1, \d s: Epoch 3 \]0;title$")
        happened, now = watch.look(case)
        self.assertEqual((happened[-1], now), ("Attempt 1 ran cleanly", "Next: the check, offline and from a clean checkout"))
        runs.verify(case, execute)
        self.assertRegex(seen[1][1], r"^Check run 1, \d s: Epoch 3 \]0;title$")
        happened, now = watch.look(case)
        self.assertEqual((happened[-1][:10], now), ("Reproduced", "The reporter is writing the report"))

    def test_new_steps_are_printed_once(self):
        self.current()
        out, rounds = io.StringIO(), []

        def sleep(seconds):
            rounds.append(seconds)
            if len(rounds) == 3:
                raise KeyboardInterrupt

        with self.assertRaises(KeyboardInterrupt):
            watch.watch(out, sleep)
        self.assertEqual(out.getvalue().count(" 1. Environment chosen"), 1)
        self.assertEqual(out.getvalue().count("Next: a run"), 3)


class Publish(Setup, unittest.TestCase):
    def test_a_run_that_was_cut_off_is_in_the_record(self):
        case = self.open("auto")
        with self.assertRaises(SystemExit):
            runs.attempt(case, mock.Mock(side_effect=SystemExit(143)))
        self.assertEqual((case.last_attempt(), case.result()), (None, None))  # It says nothing about the paper, so it can be repeated.
        case.close({"verdict": "failed", "reason": "abandoned: another paper was started before this case finished"})
        report = (reports.publish(case, self.home / "samples") / "report.md").read_text(encoding="utf-8")
        self.assertRegex(report, r"Attempt 1 was stopped from outside after \d s, so it counts neither for nor against the paper")
        self.assertIn("Abandoned: another paper was started", report)

    def test_the_record_is_copied_without_the_serial_number_and_never_replaced(self):
        case, samples = self.open("auto"), self.home / "samples"
        with self.assertRaisesRegex(RuntimeError, "verdict and a report"):
            reports.publish(case, samples)
        case.log("gpu", name="RTX", uuid="GPU-1234")
        case.close({"verdict": "failed", "reason": "x"}, gpu={"name": "RTX", "uuid": "GPU-1234"})
        reports.write(case, "It failed.")
        target = reports.publish(case, samples)
        self.assertEqual((target.name, sorted(f.name for f in target.iterdir())), ("toy-auto", ["attempts.jsonl", "report.md", "run.json"]))
        everything = "".join(f.read_text() for f in target.iterdir())
        self.assertNotIn("GPU-1234", everything)
        self.assertEqual((json.loads((target / "run.json").read_text())["case"], everything.count('"RTX"')), (case.folder.name, 2))
        with self.assertRaisesRegex(RuntimeError, "already published"):
            reports.publish(case, samples)
        nothing = Case.draft({**{k: claim()[k] for k in ("id", "repo", "commit")}, "open": True, "wanted": "81.5 on Cora"}, "step", self.home)
        for _ in range(2):
            nothing.log("claim not usable", command="python a.py", value="12", label="acc:", reason="no such line")
        nothing.close({"verdict": "not_attempted", "reason": "a person said no at: Is this right?"})
        said = (reports.publish(nothing, samples) / "report.md").read_text()  # Without a confirmed claim nobody writes a report.
        self.assertEqual(said, "# toy: Not attempted\n\nA person said no at: Is this right?\n\n- Code: https://github.com/a/b\n- Mode: step\n- Asked for: 81.5 on "
                               "Cora\n\n## Steps\n\n1. Suggestion turned down: python a.py, '12', 'acc:'. No such line. (2 times)\n")
        again = self.open("auto")
        again.close({"verdict": "reproduced", "reason": "y"})
        reports.write(again, "It worked.")
        self.assertEqual(reports.publish(again, samples).name, "toy-auto-2")
        self.assertEqual(json.loads((target / "run.json").read_text())["verdict"], "failed")


class Telegram(unittest.TestCase):
    def test_only_one_person_can_write_and_approve_and_the_token_stays_out(self):
        env = {"TELEGRAM_BOT_TOKEN": "secret", "TELEGRAM_USER_ID": "123"}
        made = setup.config(profiles.Choice(0, "m", 1024), "http://x", "t", env)
        chat = made["channels"]["telegram"]
        self.assertEqual((chat["dmPolicy"], chat["allowFrom"], chat["execApprovals"]["approvers"]), ("allowlist", ["123"], ["123"]))
        self.assertNotIn("secret", json.dumps(made))
        self.assertNotIn("channels", setup.config(profiles.Choice(0, "m", 1024), "http://x", "t"))

    def test_half_filled_or_named_users_are_refused(self):
        for env in ({"TELEGRAM_BOT_TOKEN": "x"}, {"TELEGRAM_USER_ID": "1"}, {"TELEGRAM_BOT_TOKEN": "x", "TELEGRAM_USER_ID": "@me"}):
            with self.assertRaisesRegex(ValueError, "must be a number"):
                setup.telegram(env)

    def test_env_file(self):
        self.assertEqual(setup.settings(Path(__file__).parent.parent / ".env.example"), {})
        with tempfile.TemporaryDirectory() as folder:
            file = Path(folder) / ".env"
            file.write_text('# note=1\nA="1:x=y"\nB=\n')
            self.assertEqual(setup.settings(file), {"A": "1:x=y"})


class Execute(unittest.TestCase):
    def test_stops_a_command_that_runs_too_long(self):
        import sys
        with tempfile.TemporaryDirectory() as folder:
            got = container.execute([sys.executable, "-c", "import time; print('hi', flush=True); time.sleep(30)"], 1.5, Path(folder) / "log")
        self.assertEqual((got.ok, got.problem, got.output.strip()), (False, "stopped after 2s", "hi"))

    def test_a_container_is_removed_even_if_it_was_only_just_created(self):
        import sys
        with tempfile.TemporaryDirectory() as folder, mock.patch.object(container.subprocess, "run") as docker:
            container.execute([sys.executable, "-c", "import time; time.sleep(30)"], 0.5, Path(folder) / "log", name="repro-x")
        self.assertEqual([call.args[0] for call in docker.call_args_list], [["docker", "rm", "-f", "repro-x"]] * 2)


if __name__ == "__main__":
    unittest.main()
