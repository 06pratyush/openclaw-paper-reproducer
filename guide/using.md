# How to use it

- [The chat](#the-chat)
- [Step mode or auto mode](#step-mode-or-auto-mode)
- [Any paper from a link](#any-paper-from-a-link)
- [What can work, and what cannot](#what-can-work-and-what-cannot)
- [Watch a run](#watch-a-run)
- [The answer and the report](#the-answer-and-the-report)
- [Prepared papers](#prepared-papers)

## The chat

`bash openclaw/run.sh chat` starts OpenClaw and opens the chat. Send your first message when the bottom line says `gateway connected | idle`.

- **Questions** appear in the chat. **Deny** is preselected: press ↑ and Enter to allow. A question that nobody answers within 10 minutes ends the case. It is never taken as a yes.
- **Type `/new` before the next paper.** A long chat confuses a small model.
- **Esc** stops what is running. Send the same message again to go on with the case.
- **`/exit`** closes the chat and OpenClaw.

## Step mode or auto mode

- **`step`** asks you what to check, and then before every run. If the paper's code has to be edited, you see the error and every changed line first. This is the default.
- **`auto`** only asks you what to check. Nobody looks at the edits, so an edit to the paper's code is refused, and the case ends as failed. Only one that changes nothing but where a name is imported from is allowed.

Use step mode if the code is a few years old, because it will probably need an edit. Auto mode refuses even a right one. Step mode shows it to you and asks.

## Any paper from a link

Send a GitHub link, or an arXiv link if the paper names its repo. Links to the paper on alphaXiv or Hugging Face work like arXiv's. Two together work too:

> Reproduce https://github.com/PetarV-/DGI in step mode.

An agent, the scout, then looks for one result in the README or the paper, and the command that gives it. You can also say what to check. A number and a command are the best help, and the scout then sees only these:

> Reproduce https://github.com/chennnM/GCNII in auto mode. Check the 73.4 on Citeseer. The command is:
> python -u train.py --data citeseer --layer 32 --hidden 256 --lamda 0.6 --dropout 0.7 --test

### The question before the first run

There is an example in the [README](../README.md#try-your-own-paper). Its lines mean:

- **Run**: the command. It says so if the README does not have it.
- **Default in the code**: what the command leaves open, such as the dataset or the number of epochs.
- **Must give**: the number to reach. The allowed gap is twice the ± that the authors give, or 1% of the number if that is more.
- **Read from**: the words that the code prints before the number. If they appear more than once, the last one counts.
- **Found in**: the line of the README or the paper that the number is from.
- **Doubtful**: only there if the scout insists on a claim that the harness does not trust. It says why.

If you deny it, you are asked what to check instead.

## What can work, and what cannot

It can work when

- the code is Python, public on GitHub, and prints its result as a number
- the README or the paper reports that number
- one run takes less than 30 minutes on your GPU. The check then needs two more runs like it. You can [allow up to an hour](setup.md#settings) for each
- the data is in the repo, or the code downloads it by itself

It cannot log in anywhere, accept a licence for a dataset, fetch Git submodules, or use more than one GPU. Many papers need one of these, or their code is too old to repair. Some need a package that pip can no longer get, such as DGL for the GPU. Then the case ends as failed or not attempted, with the reason.

## Watch a run

While a paper's code runs, the chat only says "running". That can take 30 minutes, and then again for the check. To see each step as it happens, and what the code prints, open a second terminal:

```bash
bash openclaw/run.sh watch
```

```
resnet20-step-20261223-150037
 1. Environment chosen: Python 3.11 with torch, torchvision
 2. A person approved: Attempt 1: resnet20
 3. Attempt 1 failed: KeyError: 'epoch'
 4. Edit to trainer.py proposed: trainer.py runs the evaluation
 5. A person approved: Edit the paper's code, then run it
 6. Attempt 2 ran cleanly
 7. A person approved: Run the final check
 8. Reproduced. Measured 91.73, claimed 91.73. That is the same, and up to 0.1 higher or lower is allowed.
Finished. Waiting for the next paper
```

## The answer and the report

When it is over, you get a message like this:

> Reproduced: Simple and Deep Graph Convolutional Networks. The paper's result was confirmed: its code gives the claimed number, within the allowed gap.
> Measured 85.4, claimed 85.5. That is 0.1 lower, and up to 0.86 higher or lower is allowed. The paper's code was not changed. The full report is in …

There are four verdicts:

- **Reproduced**: the code gives the claimed number, within the allowed gap.
- **Did not match**: the code runs, but gives another number. Better than claimed counts as a miss too.
- **Failed**: the code could not be made to run, or the final check did not happen.
- **Not attempted**: this computer cannot run it, or no result was found that can be checked.

Each run has its own folder in `~/.paper-reproducer/runs`. The report is in `case/report.md` there, and `case/attempts.jsonl` lists every event with its time.

## Prepared papers

These five come with this repo. They need no link and no question about the claim: just write the name, such as `Reproduce sgc in auto mode.`

| Name | Claim | Shows |
| --- | --- | --- |
| `sgc` | 81.0% on Cora | Environment repair, then training from scratch |
| `whisper` | 4.26% word error rate | A notebook turned into a script |
| `resnet20` | 91.73% on CIFAR-10 | The question about an edit, because the paper's script needs one. Use step mode |
| `pygcn` | 81.5% on Cora | Code that runs but does not match the paper |
| `slicegpt-6b7` | Perplexity 11.90 | A paper that is refused, because an 8 GB card cannot run it |

The first run of `whisper` downloads 490 MB and that of `resnet20` 170 MB. CIFAR-10's server is slow, so allow 15 minutes.

They were chosen to show different things, and tried by hand before any agent ran them, so their results are not a success rate. You can [prepare one yourself](../CONTRIBUTING.md#prepare-a-paper). Then the command and the way the number is read come from you, and not from an agent.
