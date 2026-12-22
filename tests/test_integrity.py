import hashlib
import json
import os
import re
import subprocess
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest import mock

from repro import case as cases
from repro import container, downloads, envspec, gpu, guard, imports, notebook, profiles, runs, setup, tools, verdict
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
        got = self.judge("model.py", "return x", "print('score 92.60'); return x")
        self.assertEqual((got.action, got.category), ("refuse", "target"))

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

    def test_says_which_line_was_copied_wrong(self):
        text = "a = load(path)\nb = a['epoch']\nc = b\nc = b\n"
        for old, problem in (("a = load(path)\nb = a['epochs']", "Line 2 of the file is: b = a['epoch']"), ("c = b", "appears 2 times"),
                             ("a = load(path)\nc = b", "do not follow each other"), (" \n", "is empty")):
            with self.assertRaisesRegex(ValueError, re.escape(problem)):
                guard.find(text, old)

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

    def test_says_when_this_gpu_has_no_pytorch_for_a_python_version(self):
        old = {**SPEC, "python": "3.8"}
        self.assertIn("needs Python 3.9 or newer", envspec.validate(old)[0])
        self.assertEqual(envspec.validate({**old, "torch_index": "cu118"}) + envspec.validate({**old, "pip": ["numpy"]}), [])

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
        for patch in (built, listed):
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
            return container.Result(0, "score 92.60\n")
        self.assertEqual(runs.attempt(case, execute)["status"], "ok")

    def test_same_state_is_not_run_twice_and_attempts_are_limited(self):
        case = self.open("auto")
        for number in range(runs.MAX_ATTEMPTS):
            runs.propose_environment(case, {"pip": [f"numpy=={number}"]})
            self.assertEqual(runs.attempt(case, self.docker(code=1))["number"], number + 1)
            with self.assertRaisesRegex(RuntimeError, "nothing has changed|closed: failed"):
                runs.attempt(case, self.docker())
        self.assertIn("no clean run after 6 attempts", case.result()["reason"])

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

    def test_a_failed_install_shows_what_pip_said_and_not_our_dockerfile(self):
        output = ("#6 1.2 Collecting x\n#6 1.3 ERROR: Cannot install a\n#6 1.3 \n#6 1.3   a needs c\n#6 1.4 [notice] new pip\n"
                  "#6 ERROR: process \"pip\" failed\n > [3/4] RUN pip\n1.3 ERROR: x\nDockerfile:3\n  3 | >>> RUN pip install a\n")
        self.assertEqual(reports.install_errors(output), "ERROR: Cannot install a\n  a needs c")
        self.assertEqual(reports.install_errors("no route to host"), "no route to host")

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
        self.assertEqual(tools.call("start", {"demo": "../x", "mode": "auto"})["status"], "rejected")

    def test_reading_is_bounded(self):
        self.current()
        self.assertEqual(tools.call("read", {})["files"], ["eval.py"])
        self.assertIn('{"path": "eval.py"}', tools.call("read", {})["do"])
        self.assertEqual(tools.call("read", {"path": "eval.py", "start_line": 5})["text"].splitlines()[0], "def main():")
        self.assertEqual(tools.call("search", {"text": "ACCURACY"})["matches"][0], "eval.py:1: from old.place import accuracy")

    def test_parallel_reads_do_not_collide(self):
        self.current()
        with ThreadPoolExecutor(6) as pool:
            got = list(pool.map(lambda _: tools.call("read", {"path": "eval.py"}), range(6)))
        self.assertEqual([g.get("problems") for g in got], [None] * 6)


class Steering(ToolSetup, unittest.TestCase):
    """How the harness keeps a small model on track."""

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
        self.assertEqual(tools.call("start", {"demo": "slicegpt-6b7", "mode": "auto"})["next"], "report")
        self.assertIn("abandoned", case.result()["reason"])
        self.assertEqual(Case.current().result()["verdict"], "not_attempted")


class Publish(Setup, unittest.TestCase):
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


if __name__ == "__main__":
    unittest.main()
