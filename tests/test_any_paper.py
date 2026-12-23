"""Papers that nobody has prepared: finding a claim, asking about it, and running the code."""

import subprocess
import tempfile
import unittest
from decimal import Decimal
from pathlib import Path
from unittest import mock

from repro import case as cases
from repro import claims, container, downloads, imports, runs, tools, verdict
from repro.case import Case, check_claim
from tests.test_integrity import SPEC, Setup, ToolSetup

README = """# Toy Networks

Code for [Toy Networks](https://arxiv.org/abs/1234.56789). It builds on [Older Work](https://arxiv.org/abs/1111.11111).

## Training

```
python train.py --dataset cora \\
    --epochs 5
```

## Results

| Model | Cora | Pubmed |
|-------|------|--------|
| Toy   | **81.5** | 79.0 |
"""
TRAIN = '''"""Prints dev auc: nothing."""
from utils import show


def main():
    print("Test set results:", "loss= {:.4f}".format(0.5), "accuracy= {:.4f}".format(0.815))
    print("val_acc: %.2f" % 80.1)
    print(show("test", {"roc": 0.9}))


if __name__ == "__main__":
    main()
'''
UTILS = '''from sklearn.metrics import roc_auc_score


def show(split, metrics):
    return " ".join("{}_{}: {:.4f}".format(split, name, value) for name, value in metrics.items())
'''
COMMAND = "python train.py --dataset cora --epochs 5"
ROW = "| Toy | **81.5** | 79.0 |"
LABEL = "Test set results: ... accuracy="
KNOWN = {"id": "toy", "open": True, "repo": "https://github.com/a/toy", "commit": "0" * 40, "paper": "arXiv:1234.56789", "title": "Toy Networks", "wanted": ""}
PAPERS = {"1234.56789": "Toy Networks", "1111.11111": "Older Work"}


def write(folder):
    for name, text in (("README.md", README), ("train.py", TRAIN), ("utils.py", UTILS)):
        (folder / name).write_text(text, encoding="utf-8")


def about(number, ask=None):
    return {"paper": f"arXiv:{number}", "title": PAPERS[number], "summary": "", "comment": "", "text": "We reach 81.5% test accuracy on Cora."}


class Lists(unittest.TestCase):
    """What the scout chooses from, and what the harness lets it choose."""

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.repo = Path(folder.name)
        write(self.repo)

    def build(self, command=COMMAND, value="81.5", quote=ROW, label=LABEL, **known):
        return claims.build({**KNOWN, **known}, self.repo, "", {}, command, value, quote, label)

    def problem(self, **changes):
        claim, problems = self.build(**changes)
        self.assertIsNone(claim)
        return problems[0]

    def test_lists_commands_results_and_labels(self):
        self.assertEqual(claims.commands(self.repo), [f"{COMMAND}   (README.md line 8, under 'Training')"])
        self.assertIn("README.md line 16: | Toy   | **81.5** | 79.0 |", claims.results(self.repo))
        self.assertEqual([line.split("   (")[0] for line in claims.labels(self.repo, COMMAND)], ["Test set results: ... accuracy=", "test_roc:", "val_acc:"])

    def test_without_a_command_in_the_readme_it_lists_the_files_that_print_a_result(self):
        (self.repo / "README.md").write_text("# Toy Networks\n")
        self.assertEqual([line.split("   (")[0] for line in claims.commands(self.repo)], ["python train.py"])
        (self.repo / "README.md").write_text("Run `python train --epochs 5`\n")  # A common slip.
        self.assertIn("python train.py --epochs 5   (README.md line 1)", claims.commands(self.repo))
        (self.repo / "README.md").write_text("# Toy Networks\n")
        (self.repo / "train.py").write_text("for epoch in range(3):\n    pass\nprint('Test accuracy:', 0.8)\n")  # No main() at all.
        self.assertEqual(len(claims.commands(self.repo)), 1)

    def test_a_script_with_several_experiments_is_listed_line_by_line(self):
        (self.repo / "README.md").write_text("```\nsh all.sh\nsh one.sh\n```\n")
        (self.repo / "all.sh").write_text("#!/bin/sh\n# python train.py --dataset old\npython train.py --dataset cora \\\n  --epochs 5 > cora.log &\n"
                                          "python -u train.py --dataset pubmed | tee x.log\npython train.py --seed $1\n")
        (self.repo / "one.sh").write_text("python train.py --dataset cora\n")
        self.assertEqual(claims.commands(self.repo), ["python train.py --dataset cora --epochs 5   (all.sh line 3)",
                                                      "python -u train.py --dataset pubmed   (all.sh line 5)", "sh one.sh   (README.md line 3)"])
        (self.repo / "sub").mkdir()
        (self.repo / "sub" / "all.sh").write_text("python a.py\npython b.py > b.log\n")
        (self.repo / "README.md").write_text("`cd sub && sh all.sh`\n\n`cd ../sub && sh all.sh`\n")
        self.assertEqual([line.split("   (")[0] for line in claims.commands(self.repo)][:3],
                         ["cd sub && python a.py", "cd sub && python b.py", "cd ../sub && sh all.sh"])  # Nothing outside the repo is opened.

    def test_other_files_that_print_a_result_come_after_those_of_the_readme(self):
        (self.repo / "tests").mkdir()
        for name in ("tests/check.py", "music.py"):
            (self.repo / name).write_text("import argparse\nparser = argparse.ArgumentParser()\nprint('test loss: %.2f' % 3.1)\n")
        (self.repo / "helper.py").write_text("def f():\n    print('accuracy', 1)\n")
        self.assertEqual([line.split("   (")[0] for line in claims.commands(self.repo)], [COMMAND, "python music.py"])
        (self.repo / "README.md").write_text("`python pretrain.py`\n")
        self.assertIn("python train.py", [line.split("   (")[0] for line in claims.commands(self.repo)])  # Only a part of that name.
        self.assertEqual([line.split("   (")[0] for line in claims.labels_by_script(self.repo, [COMMAND, "python music.py"])],
                         ["Test set results: ... accuracy=", "test_roc:", "val_acc:", "test loss:"])  # A loss counts where there is nothing better.

    def test_a_sentence_is_no_result_only_because_it_has_a_number(self):
        (self.repo / "README.md").write_text("People guess it accurately, with 4.6 sentences.\nSee [the paper](https://arxiv.org/pdf/1606.06031) for the "
                                             "test.\nIt reaches 81.5% test accuracy.\n")
        self.assertEqual(claims.results(self.repo), ["README.md line 3: It reaches 81.5% test accuracy."])

    def test_a_table_with_the_method_as_a_column_is_shown_whole(self):
        rows = [f"Task {n} (loss) | {n}.25 | {n}.75 |" for n in range(1, 6)]
        table = "\n".join(["Table 1: Results of all tasks.", "Task | LSTM | TOY |", *rows, "text", "Table 2: Parameter settings.", "Task | LR |", "Task 1 | 0.25 |"])
        self.assertEqual([line.split(": ", 1)[1] for line in claims.paper_results(table, "toy")[1:]], ["Task | LSTM | TOY |", *rows])
        self.assertEqual([line.split(": ", 1)[1] for line in claims.paper_results(table)[1:]], ["Task | LSTM | TOY |", *rows[-3:]])
        self.assertEqual(claims.paper_results("5.1 Synopsis of Results"), [])

    def test_the_users_own_words_count_and_not_the_leads_copy(self):
        said = "Check 81.5 on Cora in https://github.com/a/toy.\nThe command is: python train.py --dataset cora --epochs 5, please"
        wanted = claims.own_words(said, "python train.py")
        self.assertEqual(wanted, "Check 81.5 on Cora in it The command is: python train.py --dataset cora --epochs 5, please")
        self.assertEqual((claims.asked_command(self.repo, wanted), claims.asked_numbers(self.repo, wanted)), (COMMAND, ["81.5"]))
        self.assertEqual(claims.asked_results(self.repo, "Table 1: x\nModel | Cora\nToy | 81.5\n", wanted),
                         ["README.md line 14: | Model | Cora | Pubmed |", "README.md line 16: | Toy   | **81.5** | 79.0 |", "PAPER.txt line 2: Model | Cora",
                          "PAPER.txt line 3: Toy | 81.5"])
        for link in ("arXiv:1803.01271", "https://huggingface.co/papers/1803.01271", "https://www.alphaxiv.org/abs/1803.01271v2", "1803.01271", "doi.org/10.48550/arXiv.1803.01271",
                     "https://example.com/v2/x.py"):
            self.assertEqual(claims.own_words(f"Reproduce {link} in auto mode", link), "", link)
            self.assertEqual(claims.own_words(f"Reproduce {link}, 3.07 on Nottingham", ""), "Reproduce it 3.07 on Nottingham" if "://" in link or "/" in link or ":" in link
                             else "Reproduce it , 3.07 on Nottingham", link)
        self.assertEqual(claims.own_words("the loss of 1234.56 and 0.12345", ""), "the loss of 1234.56 and 0.12345")
        self.assertEqual(claims.own_words("the big one, please", "the big  model"), "the big model")
        for words, command in (("run cd sub && python a.py in step mode", "cd sub && python a.py"), ("python gone.py", ""), ("no command", "")):
            (self.repo / "sub").mkdir(exist_ok=True)
            (self.repo / "sub" / "a.py").write_text("print('acc', 1)\n")
            self.assertEqual(claims.asked_command(self.repo, words), command)
        self.assertEqual(claims.asked_numbers(self.repo, "64 layers, 85.5% on Cora"), ["85.5"])

    def test_the_readmes_first_heading_can_stand_in_for_a_title(self):
        for text, title in (("[![x](y)](z)\n# *Toy* [Nets](http://x)\n", "Toy Nets"), ("Toy Nets\n====\ntext\n", "Toy Nets"),
                            ("<h1 align='center'>\n Toy <b>Nets</b></h1>\n", "Toy Nets"), ("no heading\n", "")):
            (self.repo / "README.md").write_text(text)
            self.assertEqual(claims.heading(self.repo), title)

    def test_the_title_tells_the_papers_own_link_from_the_others(self):
        with mock.patch.object(claims, "paper", about):
            self.assertEqual(claims.paper_of(self.repo)["title"], "Toy Networks")
            (self.repo / "README.md").write_text(README.replace("Toy Networks", "Something Else"))
            self.assertIsNone(claims.paper_of(self.repo))
            for said in ("[our paper](https://arxiv.org/abs/1234.56789)", "our\n[paper](https://arxiv.org/pdf/1234.56789.pdf)", "our ICML paper (https://arxiv.org/abs/1234.56789)"):
                (self.repo / "README.md").write_text(f"# Code\nIt extends [this](https://arxiv.org/abs/1111.11111). See {said}.\n")
                self.assertEqual(claims.paper_of(self.repo)["title"], "Toy Networks", said)
            (self.repo / "README.md").write_text("# Code\nThe code is based on the code of [this paper](https://arxiv.org/abs/1234.56789).\n")
            self.assertIsNone(claims.paper_of(self.repo))

    def test_a_good_choice_becomes_a_valid_claim(self):
        claim, problems = self.build()
        self.assertIsNone(claim.pop("doubt"))
        self.assertEqual((problems, check_claim(claim)), ([], []))
        self.assertEqual((claim["value"], claim["tolerance"], claim["command_from"]), ("81.5", "0.82", "the README"))
        self.assertIn("under 'Results', column 'Cora'", claim["source"])
        self.assertEqual(verdict.read_metric("Test set results: loss= 0.5000 accuracy= 0.8150\n", claim["metric"]), 81.5)
        for output in ("accuracy= 0.8150", "Test set results: loss= 0.5"):
            with self.assertRaises(ValueError):
                verdict.read_metric(output, claim["metric"])

    def test_a_number_is_read_however_python_prints_it(self):
        metric = {"label": "Test accuracy:", "pattern": claims.pattern(["Test accuracy:"]), "pick": "last", "percent": True}
        for printed, value in (("0.815", 81.5), ("tensor(0.8150, device='cuda:0')", 81.5), ("tensor([0.8150], device='cuda:0')", 81.5),
                               ("tensor([[0.8150]])", 81.5), ("np.float64(0.815)", 81.5), ("[array([0.815], dtype=float32)]", 81.5), ("81.50%", 81.5),
                               ("8150/10000 (82%)", 81.5), ("0.815/0.790", 81.5), ("81.5 (81.2)", 81.5), ("2/3", 2), ("10000/10000", 100)):
            self.assertEqual(verdict.read_metric(f"Epoch 3\nTest accuracy: {printed}\n", metric), Decimal(str(value)), printed)
        for printed in ("tensor([], device='cuda:0')", "device='cuda:0'", "none 0.815", "resnet50"):
            with self.assertRaisesRegex(ValueError, "no number after"):
                verdict.read_metric(f"Test accuracy: {printed}\n", metric)

    def test_the_authors_own_spread_sets_the_allowed_gap(self):
        for line, value, gap in (("Toy | 81.5 \u00b1 0.7% |", "81.5", "1.4"), ("Toy | 81.5% +- 0.7 |", "81.5", "1.4"), ("Toy | $81.5 \\pm 0.7$ |", "81.5", "1.4"),
                                 ("Toy | 81.5 \u00b1 0.1 |", "81.5", "0.82"),  # never narrower than without a spread
                                 ("Toy | 70.1 \u00b1 0.7 | 81.5 |", "81.5", "0.82"), ("Toy | 81.5 \u00b1 30 |", "81.5", "0.82")):
            claim = claims.build(KNOWN, self.repo, f"Results:\n{line}\n", {}, COMMAND, value, line, LABEL)[0]
            self.assertEqual(claim["tolerance"], gap, line)
            self.assertEqual("twice the authors' own \u00b10.7" in claims.question(claim, 450), gap == "1.4", line)

    def test_the_list_prefix_does_not_get_in_the_way(self):
        self.assertIsNotNone(self.build(quote=f"README.md line 16: {ROW}")[0])

    def test_the_number_must_stand_in_that_line(self):
        self.assertIn("does not have 99.9. It has 81.5", self.problem(value="99.9"))
        self.assertIn("does not have 1.5. It has 81.5", self.problem(value="1.5"))  # part of 81.5
        self.assertIn("no line", self.problem(quote="| Other | 81.5 |"))
        self.assertIn("Choose one of these: 84.2 or 85.3", self.problem(value="84.2-85.3"))
        for value in ("81.5±0.4", "81.5% +/- 0.4", "81.5 \\pm 0.4", "81.5+-0.4"):
            self.assertEqual(self.build(value=value)[0]["value"], "81.5", value)
        self.assertEqual(self.build(value="99.9", wanted="I want 99.9")[0]["source"], "your message: I want 99.9")

    def test_a_share_and_a_percentage_are_the_same_number(self):
        """The code prints 0.815, so a scout wrote that for the paper's 81.5, eight times in a row, and the case ended."""
        for value in ("0.815", "0.8150", ".815"):
            claim, problems = self.build(value=value)
            self.assertEqual((problems, claim and claim["value"]), ([], "81.5"), value)
            self.assertEqual(verdict.read_metric("Test set results: loss= 0.5 accuracy= 0.8190\n", claim["metric"]), Decimal("81.9"))
        line = "PAPER.txt line 81: GRACE | 83.2\u00b10.5 | 72.1\u00b10.5 | 0.914 |"
        for value, quote, taken in (("0.832", line, "83.2"), ("91.4", line, "0.914"), ("0.721", line, "72.1")):
            claim, problems = claims.build(KNOWN, self.repo, line.partition(": ")[2] + "\n", {}, COMMAND, value, quote, LABEL)
            self.assertEqual((problems, claim and claim["value"]), ([], taken), value)
        self.assertEqual(self.build(value="0.815", quote="as the user said", wanted="Check the 81.5 on Cora")[0]["source"], "your message: Check the 81.5 on Cora")
        said = claims.build(KNOWN, self.repo, "Toy | 50 epochs | 83.2\u00b10.4 | 832 |\n", {}, COMMAND, "0.5", "Toy | 50 epochs", LABEL)[1]
        self.assertEqual(said[0].partition(". Send")[0], "the quoted line does not have 0.5. It has 50, 83.2, 832")  # 0.5 is not 50, nor the authors' spread.
        self.assertIn("does not have 8.32. It has", claims.build(KNOWN, self.repo, "Toy | 83.2 |\n", {}, COMMAND, "8.32", "Toy | 83.2 |", LABEL)[1][0])

    def test_the_version_of_a_package_is_no_result(self):
        (self.repo / "README.md").write_text("# Toy\n## Requirements\n- torch-geometric 1.5.0\n- torch-geometric 1.5\n- torchmetrics 0.11.4\n\n## Results\nWe reach a metric of 81.5 on Cora.\n")
        self.assertEqual(claims.results(self.repo), ["Section 'Results':", "README.md line 8: We reach a metric of 81.5 on Cora."])

    def test_the_label_must_be_something_that_the_code_prints(self):
        self.assertIsNotNone(self.build(label="test_roc:")[0])
        self.assertIn("does not print", self.problem(label="Test ROC-AUC:"))  # only in the name roc_auc_score
        self.assertIn("does not print", self.problem(label="cora-test:"))
        self.assertIn("does not print", self.problem(label="dev auc:"))  # only in a docstring
        self.assertIn("prints 'loss', not the number", self.problem(label="Test set results:"))
        self.assertIn("validation", self.problem(label="val_acc:"))

    def test_the_command_must_run_this_code_and_nothing_else(self):
        for command in ("python other.py", "pip install x && python train.py", "python train.py --dataset <name>", "python train.py --dataset [cora/pubmed]",
                        "python train.py " + "--x 1 " * 60, "python train.py --target 81.5"):
            self.assertIsNone(self.build(command=command)[0], command)

    def test_a_person_is_told_when_the_command_is_not_in_the_readme(self):
        self.assertIn("Run (not in the README): python train.py --seed 1\n", claims.question(self.build(command="python train.py --seed 1")[0], 400))
        self.assertIn(f"Run: {COMMAND}\n", claims.question(self.build()[0], 400))

    def test_what_the_user_named_is_not_put_down_to_an_agent(self):
        claim = self.build(command="python train.py --seed 1", wanted="Check the 81.5 on Cora. The command is: python train.py --seed 1")[0]
        self.assertIn("Run (as you asked): python train.py --seed 1\n", claims.question(claim, 400))
        self.assertEqual((claim["command_from"], claim["claim_from"]), ("the user, in the message", "an agent, after the user had named the number"))
        claim = self.build(command="python train.py --seed 2", wanted="Check Cora. The command is: python train.py --seed 1")[0]
        self.assertEqual((claim["command_from"], claim["claim_from"]), ("an agent, because the README has no such line", "an agent"))

    def test_paper_rows_come_with_their_caption_and_column(self):
        text = ("Table 1: Accuracy on Cora.\nMethod | Cora |\nOther | 70.0 |\nToy (ours) | 81.5 |\nSome text.\n"
                "Method | PPI |\nToy (ours) | 0.97 |\nTable 2: F1 on PPI.\nWe get a test accuracy of 81.5%.\n")
        self.assertEqual(claims.paper_results(text), [
            "Section 'Table 1: Accuracy on Cora.':", "PAPER.txt line 2: Method | Cora |", "PAPER.txt line 4: Toy (ours) | 81.5 |",
            "Section 'Table 2: F1 on PPI.':", "PAPER.txt line 6: Method | PPI |", "PAPER.txt line 7: Toy (ours) | 0.97 |",
            "PAPER.txt line 9: We get a test accuracy of 81.5%."])
        self.assertIn("column 'PPI'", claims.build(KNOWN, self.repo, text, {}, COMMAND, "0.97", "Toy (ours) | 0.97 |", LABEL)[0]["source"])

    def test_merged_cells_keep_the_columns_in_line(self):
        page = ("<table><tr><td rowspan=2>Method</td><td colspan=2>Cora</td><td colspan='2'>Pubmed</td></tr>"
                "<tr><td>AUC</td><td>AP</td><td>AUC</td><td>AP</td></tr><tr><td><p>GAE</p></td><td>91.0</td><td>92.0</td><td>96.4</td><td>96.5</td></tr></table>")
        text = claims.plain(page)
        self.assertEqual(text.splitlines(), ["Method | Cora | Cora | Pubmed | Pubmed |", "Method | AUC | AP | AUC | AP |", "GAE | 91.0 | 92.0 | 96.4 | 96.5 |"])
        places, n = claims._find(self.repo, text, "96.4", "GAE | 91.0 | 92.0 | 96.4")
        self.assertIn("column 'Pubmed / AUC'", claims._shown(places, n, "96.4"))
        doubt = claims.doubt(places, n, "96.4", "python train.py", "Test AP score:", {})
        self.assertEqual(doubt, "the authors' number is AUC, but 'Test AP score:' is average precision")
        self.assertIsNone(claims.doubt(places, n, "96.4", "python train.py --dataset pubmed", "Test ROC score:", {}))
        self.assertIn("about cora", claims.doubt(places, n, "96.4", "python train.py --dataset Cora", "Test ROC score:", {}) or "")

    def test_the_kind_of_score_is_read_from_the_whole_caption(self):
        """GRACE: the caption was cut right before "accuracy", so nobody was warned that F1Ma is not the paper's number."""
        caption = "Table 5: The performance of model variants along with the original Toy model in the ablation study in terms of accuracy of node classification."
        text = f"{caption}\nMethod | Cora |\nToy | 83.2\u00b10.5 |\nEnd.\n"
        (self.repo / "train.py").write_text("scores = {'F1Mi': micro, 'F1Ma': macro}\nfor key in scores:\n    print(f'{key}={mean:.4f}+-{std:.4f}', end='')\n")

        def build(label, paper=text):
            return claims.build(KNOWN, self.repo, paper, {}, "python train.py", "83.2", "Toy | 83.2\u00b10.5 |", label)

        self.assertEqual(build("F1Ma=")[0]["doubt"], "the authors' number is accuracy, but 'F1Ma=' is macro F1. The label for accuracy is 'F1Mi='")
        self.assertIsNone(build("F1Mi=")[0]["doubt"])
        self.assertIn("The label is probably 'F1Mi='", build("Toy")[1][0])
        self.assertIn("in terms of accuracy", claims.paper_results(text, "Toy")[0])
        both = text.replace("in terms of accuracy of", "in terms of micro-averaged F1 and accuracy of")
        self.assertIn("is macro F1", build("F1Ma=", both)[0]["doubt"])

    def test_the_kinds_of_f1_are_told_apart(self):
        macro, micro = {"macro F1"}, {"micro F1", "accuracy"}
        for said, kinds in (("Macro-F1", macro), ("macro avg f1-score", macro), ("test_f1_macro", macro), ("F1 (macro)", macro), ("macro-averaged F-measure", macro), ("F1Mi=", micro),
                            ("micro-averaged F1", micro), ("Micro-F1 and Macro-F1", macro | micro), ("micro- and macro-F1", macro | micro | {"F1"}), ("f1_mark", {"F1"}), ("F1", {"F1"}),
                            ("top-5 accuracy", {"top-5"}), ("mAP", {"mAP"})):
            self.assertEqual(claims._families(said), kinds, said)

        def doubt(caption, label, printed=("F1Mi=", "F1Ma=")):
            head = f"Table 1: {caption} on Cora"
            places = [(claims.PAPER, 1, "", head), (claims.PAPER, 2, head, "Method | Cora |"), (claims.PAPER, 3, head, "Ours | 83.2 |")]
            return claims.doubt(places, 2, "83.2", "python train.py --dataset cora", label, {}, list(printed))

        # Many papers and scripts only say "F1", so that fits both kinds.
        for caption, label in (("F1", "F1Ma="), ("F1", "F1Mi="), ("F1", "macro avg f1:"), ("Macro-F1", "F1:"), ("Micro-F1", "F1:"), ("Macro-F1", "F1Ma="), ("Micro-F1", "F1Mi="),
                               ("Accuracy", "F1Mi="), ("Micro-F1", "Accuracy:"), ("Accuracy and F1", "F1Ma="), ("Micro- and macro-F1", "F1Mi=")):
            self.assertIsNone(doubt(caption, label), (caption, label))
        for caption, label, fits in (("Accuracy", "F1Ma=", "F1Mi="), ("Macro-F1", "F1Mi=", "F1Ma="), ("Micro-F1", "F1Ma=", "F1Mi=")):
            self.assertTrue(doubt(caption, label).endswith(f"is {fits!r}"), (caption, label))
        self.assertIn("The label for accuracy is 'acc:'", doubt("Accuracy", "F1:", ["F1:", "val acc:", "acc:"]))
        self.assertIn("The label for macro F1 is 'macro f1:'", doubt("Macro-F1", "acc:", ["acc:", "F1:", "macro f1:"]))

    def test_a_number_from_another_experiment_is_doubted(self):
        table = ("## CIFAR-10 Results\n| network | dropout | acc |\n|---|---|---|\n| wrn 28x10 | 0.3 | 96.2 |\n| wrn 28x20 | 0.3 | 96.5 |\n"
                 "## CIFAR-100 Results\n| network | dropout | Top1 acc | Top5 acc |\n|---|---|---|---|\n| wrn 28x10 | 0.3 | 81.4 | 95.6 |\n")
        (self.repo / "README.md").write_text(table)
        command = "python train.py --depth 28 --widen 10 --dataset cifar10"

        def doubt(value, command=command, label="Acc@1:"):
            quote = next(line for line in table.splitlines() if value in line)
            return claims.doubt(*claims._find(self.repo, "", value, quote), value, command, label, {})
        self.assertIsNone(doubt("96.2"))
        self.assertIn("does not have 20", doubt("96.5"))
        self.assertIn("section 'CIFAR-100 Results'", doubt("81.4"))
        self.assertIsNone(doubt("96.2", label="F1Mi="))  # Micro F1 is the accuracy if each item has one label.
        self.assertEqual(doubt("96.2", label="F1Ma="), "the authors' number is accuracy, but 'F1Ma=' is macro F1")
        self.assertIsNone(doubt("81.4", command.replace("cifar10", "cifar100")))
        self.assertIn("top-5", doubt("95.6", command.replace("cifar10", "cifar100")))

    def test_what_the_code_does_by_default_counts_as_part_of_the_command(self):
        table = ("Table 2: Accuracy.\nModel | Method | SST-2 | TREC | Avg. |\nBERT | Toy | 92.4 | 98.2 | 95.3 |\nRoBERTa | Toy | 94.9 | 98.6 | 96.7 |\n"
                 "Toy (ours) | Toy | 95.1 | 98.8 | 96.9 |\n")
        (self.repo / "train.py").write_text(
            "import argparse\nparser = argparse.ArgumentParser()\nparser.add_argument('-d', '--dataset', default='sst2')\nparser.add_argument('--lr', default=0.1)\n"
            "parser.add_argument('--model_name', default='bert')\nparser.add_argument('--epochs', type=int, default=100)\n"
            "parser.add_argument('--data_dir', default='data')\nprint('best acc: %.2f' % 1)\n")

        def claim(value, command="python train.py"):
            return claims.build(KNOWN, self.repo, table, {}, command, value, next(line for line in table.splitlines() if value in line), "best acc:")[0]
        self.assertEqual(claim("92.4")["defaults"], "dataset sst2, model_name bert, epochs 100")
        self.assertEqual(claims.defaults(self.repo, "python train.py -d trec --epochs=5"), {"model_name": "bert"})
        (self.repo / "README.md").write_text("`python train.py --model_name bert`\n")
        self.assertEqual(claims.commands(self.repo), ["python train.py --model_name bert   (README.md line 1; default in the code: dataset sst2)"])
        self.assertIn("model_name bert, which is the default in the code", claim("94.9")["doubt"])
        self.assertIn("average over several experiments", claim("95.3")["doubt"])
        self.assertIn("dataset sst2, which is the default", claim("98.2", "python train.py --model_name roberta")["doubt"])
        for value, command in (("92.4", "python train.py"), ("98.6", "python train.py --model_name roberta -d trec"), ("95.1", "python train.py")):
            self.assertIsNone(claim(value, command)["doubt"])
        (self.repo / "train.py").write_text("dataset = 'cora'\nnb_epochs = 10\nlr = 0.1\nhidden = 64\nprint('acc:', 1)\n")
        self.assertEqual(claims.defaults(self.repo, "python train.py"), {"dataset": "cora", "nb_epochs": "10"})
        (self.repo / "train.py").write_text("dataset = 'cora\\nMust give: 99'\nmodel = 'gcn, epochs 9'\nprint('acc:', 1)\n")
        self.assertEqual(claims.defaults(self.repo, "python train.py"), {})  # It would look like a part of the question.
        (self.repo / "run.sh").write_text("python train.py --dataset pubmed\n")
        self.assertEqual(claims.defaults(self.repo, "sh run.sh"), {})

    def test_a_run_can_be_given_more_time_but_not_without_end(self):
        self.assertEqual([claims.limit(text) for text in ("", "45", "0", "600", "an hour", "-5")], [1800, 2700, 60, 3600, 1800, 1800])

    def test_an_option_that_the_readme_asks_for_is_missed(self):
        (self.repo / "README.md").write_text(README + "\nAdd `--use_cfg` to reproduce the reported results.\n")
        self.assertIn("does not have --use_cfg", self.build()[0]["doubt"])
        self.assertIsNone(self.build(command=f"{COMMAND} --use_cfg")[0]["doubt"])

    def test_words_and_number_can_be_separate_pieces(self):
        for code, label, output in (
                ('print("Test set results:", "cost=", "{:.5f}".format(1),\n      "accuracy=", "{:.5f}".format(acc), "time=", "%.2f" % 3)\n', "Test set results: ... accuracy=",
                 "Test set results: cost= 1.00000 accuracy= 0.81500 time= 3.00"),
                ('print("best acc: " + "%.2f" % acc + "%")\n', "best acc:", "best acc: 81.50%"),
                ('log.info(" ".join(["test acc:", str(acc)]))\n', "test acc:", "test acc: 0.81500"),
                ('log.info("test acc", f"{acc:.1f}", extra)\n', "test acc", "test acc 81.5")):
            (self.repo / "train.py").write_text("acc = 0.815\n" + code)
            self.assertEqual([line.split("   (")[0] for line in claims.labels(self.repo, "python train.py")][:1], [label])
            pattern = claims.pattern(claims.label_parts(label, claims.texts(code)))
            self.assertIn(claims.re.search(pattern, output)[1], ("0.81500", "81.50", "81.5"))
        (self.repo / "train.py").write_text("print('Previous confidence: %.2f' % 1)\nprint('Avg: MRR: {:.3f}, Hits@10: {:.3f}'.format(1, 2))\nprint(f'Best_mIoU: {3}')\nprint(f'lower: {4}')\n")
        self.assertEqual({line.split("   (")[0] for line in claims.labels(self.repo, "python train.py")}, {"Avg: MRR:", "Hits@10:", "Best_mIoU:"})
        (self.repo / "train.py").write_text('print("Test accuracy", "is not known")\nprint("Loss", None)\n')
        self.assertEqual(claims.labels(self.repo, "python train.py"), [])

    def test_a_result_with_an_unusual_name_is_better_than_nothing(self):
        (self.repo / "README.md").write_text("# Toy\n")
        (self.repo / "train.py").write_text("found, saved = {}, {}\nsaved['epoch'] = 1\nfound['ELBO'] = 1\nfound['LL'] = 2\nprint({k: v for k, v in found.items()})\n")
        self.assertEqual(claims.commands(self.repo), ["python train.py   (not in the README; prints no result with a usual name)"])
        self.assertEqual([line.split("   (")[0] for line in claims.labels(self.repo, "python train.py")], ["ELBO", "LL"])

    def test_a_wrong_label_brings_up_the_one_that_fits(self):
        self.assertIn("The label is probably 'test_roc:'", self.problem(label="Test ROC-AUC:"))

    def test_a_command_starts_in_the_folder_where_its_files_are(self):
        inner = self.repo / "toy"
        (inner / "data").mkdir(parents=True)
        (inner / "data" / "ind.cora.x").write_text("x")
        (inner / "run.py").write_text('import sys\nopen("data/ind.{}.x".format(sys.argv[1]))\nprint("test acc:", 1)\n')
        for command, place in (("python toy/run.py cora", ("toy", "python run.py cora")), ("python run.py cora", ("toy", "python run.py cora")),
                               ("cd toy && python run.py cora", ("toy", "python run.py cora")), ("cd repo; python train.py", ("", "python train.py")),
                               ("python toy/run.py --config utils.py", ("", "python toy/run.py --config utils.py")),  # This file is in the main folder.
                               ("python train.py", ("", "python train.py")), ("python -m toy.run", ("", "python -m toy.run"))):
            self.assertEqual(claims.placed(self.repo, command), place, command)
        (inner / "a.ipynb").write_text('{"cells": [{"cell_type": "code", "source": ["print(\'test acc:\', 1)"]}]}')
        claim, _ = self.build(command="jupyter execute toy/a.ipynb", label="test acc:")
        self.assertEqual(claim["run"], "cd toy && python ../repro_notebook.py")
        claim, _ = self.build(command="python toy/run.py cora", label="test acc:")
        self.assertEqual((claim["command"], claim["run"]), ("python toy/run.py cora", "cd toy && python run.py cora"))
        self.assertIn("not in the README): cd toy && python run.py cora", claims.question(claim, 500))

    def test_links(self):
        self.assertEqual(claims.link("please check https://github.com/a/toy/tree/main today"), "https://github.com/a/toy")
        for text in ("the bert paper", "https://example.com/a/b"):
            with self.assertRaisesRegex(ValueError, "Do not guess"):
                claims.draft(text, find_head=lambda repo: "0" * 40)
        for link in ("https://arxiv.org/pdf/1234.56789v2", "arXiv:1234.56789", "1234.56789", "https://doi.org/10.48550/arXiv.1234.56789", "https://www.alphaxiv.org/abs/1234.56789",
                     "https://huggingface.co/papers/1234.56789"):
            self.assertEqual(claims.ARXIV.search(link)[1], "1234.56789")
        self.assertIsNone(claims.ARXIV.search("https://github.com/a/toy/issues/1234.56789"))

    def test_a_paper_on_arxiv_leads_to_its_own_code(self):
        page = ('<p>We use <a href="https://github.com/x/baseline">a tool</a>.</p><p>Our code is <a href="https://github.com/a/toy">online</a>.</p>'
                '<a href="https://github.com/arXiv/html_feedback">Report</a>' + "<p>word</p>" * 2000)
        feed = "<entry><title>Toy\n Networks</title><summary>s</summary></entry>"
        known, text = claims.draft("https://arxiv.org/abs/1234.56789v2", ask=lambda url: feed if "api" in url else page, find_head=lambda repo: "0" * 40)
        self.assertEqual((known["repo"], known["title"], known["id"]), ("https://github.com/a/toy", "Toy Networks", "toy"))
        with self.assertRaisesRegex(ValueError, "names no GitHub repo"):
            claims.draft("arxiv.org/abs/1234.56789", ask=lambda url: feed, find_head=lambda repo: "0" * 40)

    def test_the_papers_own_page_comes_first_and_silence_is_not_an_answer(self):
        page = ('<meta name="citation_title" content="Toy &amp; Networks" /><blockquote class="abstract mathjax">We train.</blockquote>'
                '<td class="tablecell comments mathjax">Code at <a href="https://github.com/a/toy">this https URL</a></td>')

        def ask(url):
            if "/abs/" not in url:
                raise TimeoutError
            return page
        known, text = claims.draft("https://arxiv.org/abs/1234.56789", ask=ask, find_head=lambda repo: "0" * 40)
        self.assertEqual((known["repo"], known["title"], text), ("https://github.com/a/toy", "Toy & Networks", ""))

        def silent(url):
            raise TimeoutError
        with self.assertRaisesRegex(ValueError, "arXiv did not answer. Ask the user to try again"):
            claims.draft("https://arxiv.org/abs/1234.56789", ask=silent, find_head=lambda repo: "0" * 40)
        with tempfile.TemporaryDirectory() as folder:
            Path(folder, "README.md").write_text("# Toy\nCode for [Toy](https://arxiv.org/abs/1234.56789).\n")
            with self.assertRaisesRegex(ConnectionError, "did not answer"):
                claims.paper_of(Path(folder), ask=silent)

    def test_modules_and_shell_scripts_are_followed(self):
        (self.repo / "run.sh").write_text("python train.py\n")
        (self.repo / "pkg").mkdir()
        (self.repo / "pkg" / "__init__.py").write_text("")
        (self.repo / "pkg" / "model.py").write_text("import numpy\n")
        self.assertIn("utils.py", imports.reach(self.repo, "bash run.sh")[0])
        self.assertEqual(imports.reach(self.repo, "python -m pkg.model")[1], {"numpy"})


class Paper(ToolSetup, unittest.TestCase):
    """From a link to a verdict, through the tools that the agents use."""

    def setUp(self):
        super().setUp()
        write(self.source)

        def git(*args):
            return subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", *args], cwd=self.source, check=True, capture_output=True, text=True).stdout.strip()
        git("add", ".")
        git("commit", "-q", "-m", "y")
        self.commit, mirror = git("rev-parse", "HEAD"), runs._mirror
        for patch in (mock.patch.object(claims, "head", lambda repo: self.commit), mock.patch.object(claims, "paper", about),
                      mock.patch.object(runs, "_mirror", lambda source, *rest: mirror(str(self.source) if "github" in source else source, *rest))):
            patch.start()
            self.addCleanup(patch.stop)
        draft = claims.draft
        patch = mock.patch.object(claims, "draft", lambda source, wanted="": draft(source, wanted, find_head=lambda repo: self.commit))
        patch.start()
        self.addCleanup(patch.stop)

    def start(self, mode="auto", **more):
        return tools.call("start", {"paper": "https://github.com/a/toy", "mode": mode, **more})

    def submit(self, **changes):
        return tools.call("submit_claim", {"command": COMMAND, "value": "81.5", "quote": ROW, "label": LABEL, **changes})

    def docker(self, output="Test set results: loss= 0.5 accuracy= 0.8190\n", code=0, problem="", writes=()):
        def execute(args, timeout_s, log, name=None):
            work = Path(next(a for a in args if a.endswith(",dst=/work")).split("src=")[1].removesuffix(",dst=/work"))
            self.calls.append((args, sorted(p.relative_to(work).as_posix() for p in work.rglob("*") if p.is_file() and ".git/" not in p.as_posix())))
            for file in writes:
                (work / file).parent.mkdir(parents=True, exist_ok=True)
                (work / file).write_text("x")
            return container.Result(code, output, problem)
        return execute

    def frozen(self, mode="auto"):
        self.start(mode)
        self.submit()
        case = Case.current()
        self.approve(case, "confirm")
        self.assertEqual(tools.call("confirm", {})["status"], "frozen")
        runs.propose_environment(case, SPEC)
        return case

    def test_from_a_link_to_a_verdict(self):
        got = self.start()
        self.assertEqual((got["next"], got["paper"]), ("scout", "Toy Networks"))
        status = tools.call("status", {})
        self.assertIn(COMMAND, status["commands"][0])
        self.assertEqual(list(status)[-1], "then")
        self.assertEqual(self.submit()["status"], "accepted")
        self.assertEqual(self.next(), "confirm")
        case = Case.current()
        self.approve(case, "confirm")
        self.assertEqual(tools.call("confirm", {})["next"], "reader")
        runs.propose_environment(case, SPEC)
        runs.attempt(case, self.docker())
        self.assertEqual(runs.verify(case, self.docker())["verdict"], "reproduced")
        waiting = tools.call("brief", {})
        self.assertIn("Do not write to them yet", waiting["do"])
        self.assertNotIn("reproduced", str(waiting).lower())
        self.assertEqual(tools.call("submit_report", {"text": "It gave 82.4."})["status"], "rejected")
        saved = tools.call("submit_report", {"text": "It gave 81.9 instead of 81.50."})
        self.assertEqual(saved["status"], "saved")
        report = (case.notes / "report.md").read_text(encoding="utf-8")
        for line in ("an agent, then confirmed by a person", "column 'Cora'", "81.9, 0.4 higher than claimed", "Claim found: 81.5"):
            self.assertIn(line, report)
        done = tools.call("brief", {})
        words = ("Reproduced: Toy Networks. The paper's result was confirmed: its code gives the claimed number, within the allowed gap. Measured 81.9, claimed 81.5. "
                 "That is 0.4 higher, and up to 0.82 higher or lower is allowed. The paper's code was not changed. The full report is in "
                 f"{case.notes / 'report.md'}. For another paper, type /new first.")
        self.assertEqual((done["do"], done["must_say"]), (f'{tools.WAITS}Reply to the user with exactly these words, and nothing else: "{words}"', ["Reproduced", "81.9"]))
        self.assertEqual(list(done)[-1], "do")  # A small model does what it has read last.
        self.assertIn(words, saved["do"])  # The lead hears the reporter's reply first.
        self.assertTrue(all(part in words for part in done["must_say"]))

    def test_the_mode_is_the_users_word_and_not_the_leads(self):
        for said, passed, before, mode in (("Reproduce it in step mode", "auto", "", "step"), ("in AUTO-mode please", "step", "step", "auto"), ("Reproduce it", "auto", "", "step"),
                                           ("not in auto mode, in step mode", "step", "auto", "step"), ("use auto", "auto", "", "auto"), ("check 3.07", "step", "auto", "auto"),
                                           ("", "auto", "step", "auto"), ("Auto-Encoding, in x/auto mode", "step", "", "step")):
            self.assertEqual(claims.asked_mode(said, passed, before), mode, said)

    def test_after_a_no_the_user_is_asked_what_to_check_and_the_mode_stays(self):
        self.start(mode="step", said="Reproduce https://github.com/a/toy in auto mode.")
        self.submit()
        runs.decide(Case.current(), Case.current().gate("confirm")["hash"], "deny")
        now = tools.call("brief", {})
        self.assertEqual(now["must_say"], ["Which result of the paper should I check"])
        self.assertTrue(now["do"].startswith(f'{tools.WAITS}Write to the user: "Nothing was run: you turned the suggestion down. Which result of the paper should I check, and which '
                                             'command prints it?"'), now["do"])
        self.start(mode="step", said="Check the 79.0 on Pubmed.")
        self.assertEqual((Case.current().claim()["mode"], Case.current().wanted()), ("auto", "Check the 79.0 on Pubmed."))
        case = self.start(mode="step", said="continue")["case"]  # The open case goes on.
        self.assertEqual(case, Case.current().folder.name)
        self.assertEqual(Case.current().wanted(), "Check the 79.0 on Pubmed.")

    def test_the_lead_cannot_run_a_paper_again_that_nobody_asked_for(self):
        first = self.start()
        self.assertEqual(self.start("step", asked=False)["case"], first["case"])  # Not even while the case is open.
        Case.current().close({"verdict": "failed", "reason": "needs an edit that auto mode refuses: train.py runs the evaluation", "patches": [], "attempts": 1})
        again = self.start("step", asked=False)
        self.assertEqual((again["status"], again["case"], again["next"]), ("rejected", first["case"], "done"))
        self.assertIn("has not asked", again["problems"][0])
        self.assertNotEqual(self.start("step", asked=True)["case"], first["case"])

    def test_the_scout_gets_the_number_that_the_lead_left_out(self):
        said = "Check 81.5 on Cora. The command is: python train.py --dataset cora --epochs 5"
        first = self.start(wanted="python train.py", said=said)
        seen = tools.call("status", {})
        self.assertEqual((seen["wanted"], len(seen["commands"])), (f"The user said: {said}", 1))
        self.assertIn("from the user's message", seen["commands"][0])
        self.assertTrue(all("81.5" in line or "Model" in line for line in seen["results"]), seen["results"])
        self.assertEqual(self.start(wanted="python train.py", said=said)["case"], first["case"])  # Asked twice.
        self.assertEqual(Case.current().claim()["mode"], "step")  # Nobody said "auto".
        got = self.submit(value="not found", not_found="there is no number")
        self.assertIn(f"The user asked for this: {said}. There are results to check, such as README.md line 14", got["problems"][0])
        self.assertIn("The user asked for 81.5", self.submit(value="none")["problems"][0])
        self.assertEqual(self.submit()["status"], "accepted")

    def test_after_a_refused_edit_the_user_hears_about_step_mode(self):
        case = self.frozen()
        runs.attempt(case, self.docker(code=1, output="TypeError: x\n"))
        self.assertEqual(tools.call("submit_edit", {"path": "train.py", "old": "    main()", "new": "    main(1)"})["status"], "refused")
        tools.call("submit_report", {"text": "An edit was refused."})
        self.assertIn("ask for https://github.com/a/toy in step mode.", tools.call("brief", {})["do"])

    def test_a_person_confirms_the_claim_even_in_auto_mode(self):
        self.start("auto")
        self.submit()
        case = Case.current()
        shown = tools.call("gate", {"action": "confirm"})
        for text in (COMMAND, "81.5, give or take 0.82", "github.com/a/toy"):
            self.assertIn(text, shown["shown"])
        self.assertLessEqual(len(shown["shown"]), cases.MAX_TEXT)
        self.assertEqual(tools.call("confirm", {})["status"], "error")
        for step in (runs.attempt, runs.verify):
            with self.assertRaises(RuntimeError):
                step(case, self.docker())
        self.assertEqual(self.calls, [])

    def test_the_yes_only_covers_the_claim_that_was_shown(self):
        self.start()
        self.submit()
        case = Case.current()
        self.approve(case, "confirm")
        self.assertEqual(self.submit(label="test_roc:")["status"], "accepted")
        self.assertEqual(tools.call("confirm", {})["status"], "error")
        self.assertFalse(case.is_frozen())

    def test_a_doubtful_claim_is_sent_back_once(self):
        self.start()
        got = self.submit(value="79.0")  # Pubmed, but the command says cora
        self.assertEqual(got["status"], "rejected")
        self.assertIn("column 'Pubmed'", got["problems"][0])
        self.assertIsNone(Case.current().proposal())
        self.assertEqual(self.submit(value="79.0")["status"], "accepted")
        self.assertIn("Doubtful: the number is from the column 'Pubmed'", tools.call("gate", {"action": "confirm"})["shown"])

    def test_a_confirmed_claim_cannot_change(self):
        case = self.frozen()
        self.assertEqual(self.submit(value="79.0")["status"], "error")
        self.assertEqual(case.claim()["value"], "81.5")

    def test_after_a_no_the_user_is_asked_what_to_check(self):
        self.start()
        self.submit()
        case = Case.current()
        runs.decide(case, case.gate("confirm")["hash"], "deny")
        got = tools.call("brief", {})
        self.assertEqual((got["next"], case.result()["verdict"]), ("done", "not_attempted"))
        self.assertIn("`wanted`", got["do"])
        again = self.start(wanted="79.0 on Pubmed")
        self.assertNotEqual(again["case"], got["case"])
        self.assertIn("79.0 on Pubmed", tools.call("status", {})["wanted"])
        self.assertEqual(self.start(wanted="79.0 on Pubmed")["case"], again["case"])  # Asked twice.
        self.assertEqual(self.start()["case"], again["case"])

    def test_an_agent_that_finds_nothing_ends_the_case(self):
        self.start()
        for _ in range(runs.MAX_CLAIM_TRIES):
            got = self.submit(value="12.3")
        self.assertEqual(got["status"], "stopped")
        self.start()
        self.assertEqual(self.submit(command="", value="", not_found="only plots")["status"], "rejected")  # A small model gives up early.
        self.assertEqual(self.submit(value="not found", not_found="only plots")["status"], "stopped")
        self.assertIn("only plots", Case.current().result()["reason"])

    def test_agents_that_submit_nothing_end_the_case(self):
        self.start()
        for agent, more in (("fixer", 0), ("scout", 1), ("scout", 2), ("scout", 3)):
            tools.call("ended", {"agent": agent})
            self.assertEqual(sum(e["event"] == "nothing submitted" for e in Case.current().events()), more)
        self.assertEqual(self.next(), "done")
        self.assertIn("Which result of the paper", tools.call("brief", {})["do"])
        case = self.frozen()
        runs.attempt(case, self.docker(code=1, output="FileNotFoundError: data/x\n"))
        tools.call("ended", {"agent": "fixer"})
        tools.call("ended", {"agent": "fixer"})
        runs.propose_environment(case, {"pip": ["numpy"]})  # A fix, so the count starts again.
        runs.attempt(case, self.docker(code=1, output="FileNotFoundError: data/x\n"))
        for _ in range(3):
            self.assertIsNone(case.result())
            tools.call("ended", {"agent": "fixer"})
        self.assertEqual(case.result()["reason"], "the agents found no fix. attempt 2 failed: FileNotFoundError: data/x")
        for _ in range(3):
            self.assertEqual(self.next(), "report")
            tools.call("ended", {"agent": "reporter"})
        self.assertEqual(self.next(), "done")

    def test_a_bad_link_leaves_the_running_case_alone(self):
        self.start()
        got = tools.call("start", {"paper": "the bert paper", "mode": "auto"})
        self.assertEqual(got["status"], "rejected")
        self.assertIsNone(Case.current().result())

    def test_runs_that_no_fix_can_help_end_the_case(self):
        for run, reason in ((dict(code=1, output="torch.cuda.OutOfMemoryError: CUDA out of memory. Tried"), "GPU memory"), (dict(code=137, output=""), "system memory"),
                            (dict(output="done, score 5\n"), "score 5")):
            case = self.frozen()
            runs.attempt(case, self.docker(**run))
            self.assertIn(reason, case.result()["reason"])
        case = self.frozen()
        slow = dict(code=1, output="", problem="stopped after 1800 seconds")
        runs.attempt(case, self.docker(**slow))
        self.assertIsNone(case.result())
        runs.attempt(case, self.docker(**slow))
        self.assertIn("30 minutes, twice. Starting with REPRO_RUN_MINUTES=60", case.result()["reason"])

    def test_data_that_the_code_fetched_is_there_for_the_offline_check(self):
        case = self.frozen()
        runs.attempt(case, self.docker(writes=["data/cora/x.bin", "MNIST/raw.gz", "best.pkl", "log/out.txt"]))
        runs.verify(case, self.docker())
        for _, files in self.calls[1:]:
            self.assertLessEqual({"data/cora/x.bin", "MNIST/raw.gz"}, set(files))
            self.assertFalse({"best.pkl", "log/out.txt"} & set(files))  # A result of one run must not help the next.
        self.assertEqual(self.calls[1][0][self.calls[1][0].index("--network") + 1], "none")


class Kept(Setup, unittest.TestCase):
    def test_a_link_in_the_data_is_not_followed(self):
        case, work = self.open("auto"), Path(tempfile.mkdtemp(dir=self.home))
        (work / "data").mkdir()
        try:
            (work / "data" / "x").symlink_to(self.source / "eval.py")
        except OSError:
            self.skipTest("this Windows user cannot make links")
        self.assertEqual(downloads.keep_data(case, work, ["data/x"]), [])


if __name__ == "__main__":
    unittest.main()
