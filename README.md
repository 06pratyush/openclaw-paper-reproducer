# Paper Reproducer

Send a link to a machine learning paper's code, and a team of local [OpenClaw](https://openclaw.ai) agents finds a
result to check, gets the code running on your own GPU, repairs what broke, and tells you whether the published
number holds up. No cloud model is involved.

> Reproduce https://github.com/Diego999/pyGAT in auto mode.

The agents never decide what counts as success, or whether it worked. You confirm the result to check. A separate script re-runs the repaired code from a clean
checkout with the network off, and that script writes the verdict.

## How it works

```
you ── OpenClaw Gateway ── lead ──spawns── scout / reader / fixer / reporter
              │                    (no shell, no file access)
              │ plugin: 11 tools + the approval question
              ▼
        repro harness (Python) ── Ollama, unloaded while an experiment uses the GPU
              │
    ┌─────────┴──────────┐
 attempt container    check container
 network on           network off
```

1. **Pre-flight.** Does it fit this GPU, memory and disk? If not, it stops before downloading anything.
2. **Scout** picks one result from the README or the paper, the command that gives it, and the words that the code prints
   before the number. The harness checks that all of these really stand there. **You confirm the choice**, in both modes.
3. **Reader** reads the repo and submits a Python version and package list.
4. **Attempt.** The harness builds a container and runs the paper's command. For a paper from a link, it also sets a few variables: no Weights & Biases
   login, no windows for plots, no output held back, and files saved with an old PyTorch may be loaded.
5. **Fixer** reads the error and submits one fix. The harness adds what a small model cannot know: which versions of a package pip can still install, or what
   a function of the installed version takes now. Steps 4 and 5 repeat, up to 6 attempts. Installs that fail have a limit of 6 of their own.
6. **Check.** The harness runs the command again offline, 2 or 3 times, and compares the result with the claim.
7. **Reporter** explains what happened. The numbers and the verdict come from the harness.

The five [prepared papers](#prepared-papers) skip step 2, because their claims come with this repo.

| Mode | What you decide |
| --- | --- |
| `step` | The result to check, and every run. If the paper's code has to be edited, you see the error and every changed line first |
| `auto` | Only the result to check. An edit that could change the result is refused, and the case ends as failed |

If you name no mode, it is `step`.

## Any paper

Send a GitHub link, or an arXiv link if the paper names its repo. Links to the paper on alphaXiv or Hugging Face work like arXiv's. Two together work too:

> Reproduce https://github.com/PetarV-/DGI in auto mode.

You can also say what to check. A number and a command are the best help, and the scout then sees only these:

> Reproduce https://github.com/chennnM/GCNII in auto mode. Check the 73.4 on Citeseer. The command is:
> python -u train.py --data citeseer --layer 32 --hidden 256 --lamda 0.6 --dropout 0.7 --test

Before anything runs, you are asked something like this:

```
Code: github.com/PetarV-/DGI
Run (not in the README): python execute.py
Default in the code: dataset cora, nb_epochs 10000
Must give: 82.3, give or take 1.2 (twice the authors' own ±0.6)
Read from: the last number printed after "Average accuracy:"
Found in: PAPER.txt line 124, under 'Table 2: Summary of results in terms of classification accur', column 'Transductive / Cora': DGI (ours) | 82.3 ± 0.6% | ...
Paper: Deep Graph Infomax
```

**Read it before you allow it.** The scout is a small model, and it can pair a command with the wrong row of a table. The harness
catches some of these mistakes, not all. If the scout insists on a claim that the harness does not trust, a line that starts with `Doubtful` says why. Check too that
the paper's number and the words before the printed one mean the same kind of score, because accuracy is not macro F1. And check that the command trains for as long as the paper did: some
examples stop after one epoch. If you deny it, you are asked what to check instead.

When it is over, you get a message like this. The harness drafts it. If the verdict or the measured number is missing from what the agent tells you, the plugin sends it back:

> Reproduced: Simple and Deep Graph Convolutional Networks. The paper's result was confirmed: its code gives the claimed number, within the allowed gap.
> Measured 85.4, claimed 85.5. That is 0.1 lower, and up to 0.86 higher or lower is allowed. The paper's code was not changed. The full report is in …

It can work when

- the code is Python, public on GitHub, and prints its result as a number
- the README or the paper reports that number
- one run takes less than 30 minutes on your GPU. The check then needs two more runs like it. To allow up to an hour for each, start with
  `REPRO_RUN_MINUTES=60 bash openclaw/run.sh chat`
- the data is in the repo, or the code downloads it by itself

It cannot log in anywhere, accept a licence for a dataset, fetch Git submodules, or use more than one GPU. Many papers need one of
these, or their code is too old to repair. Some need a package that pip can no longer get, such as DGL for the GPU. Then the case ends as failed or not attempted, with the reason.

Use step mode if the code is a few years old. In many small repos one script both trains and scores, and auto mode refuses every edit to such a file, even a
right one. Step mode shows you the edit and asks.

The allowed gap is twice the ± that the authors give, or 1% of the number if that is more.

## What keeps the verdict honest

- The claim, command, metric pattern and tolerance are frozen and hashed before the first run.
- An agent can only suggest a claim. The number must stand in the README, the paper or your message, and only a person can confirm it.
- Agents get no shell. They can only submit package names, a few harmless settings and small text edits, and the harness judges each one.
- Only an edit that changes where a name is imported from passes by itself. Everything else needs you.
- An approval covers one exact state of the case. Any change after it needs a new one.
- An edit you refuse is not asked again, and the third refusal ends the case as failed.
- An edit that contains the claimed number is refused.
- For the prepared papers, large downloads are checked against a SHA-256 that is part of the claim, and the metric must appear exactly
  once in the output. For any other paper, the last number after the confirmed words counts.
- Better than claimed is still a miss.
- A verdict closes the case. Starting another paper early is recorded as abandoned, not deleted.

## Set up

You need Linux or WSL2 with an NVIDIA GPU of at least 6 GB, [Docker](https://docs.docker.com/engine/install/)
with the [NVIDIA container toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html),
[Ollama](https://ollama.com/download), Python 3.11 or newer, and Node 26. Keep 40 GB of disk free: a PyTorch image takes about
11 GB, though papers share most of it. On WSL, that means on your Windows drive. When that is full, WSL stops.

In WSL, clone into your Linux home folder. OpenClaw refuses to load plugins from `/mnt/c`.

```bash
git clone https://github.com/06pratyush/openclaw-paper-reproducer.git ~/openclaw-paper-reproducer
cd ~/openclaw-paper-reproducer
npm install -g openclaw@2026.12.17 --allow-scripts=openclaw
ollama pull qwen3.5:4b                 # 8 GB cards; see the table below for larger ones

export PYTHONPATH=harness
python3 -m repro doctor                # GPU, driver, Docker, Ollama
python3 -m repro setup                 # picks the best model that fits, writes the OpenClaw config
bash openclaw/run.sh chat              # starts OpenClaw and opens the chat
```

When the bottom of the chat says `gateway connected | idle`, type `Reproduce sgc in step mode.`, or send a link. In the old Windows console, paste it with a
right-click, because Ctrl+V does nothing there. In Windows Terminal, Ctrl+V works. Approval questions
appear in the chat. **Deny** is preselected: press ↑ and Enter to allow. A question that nobody answers within 10 minutes ends the
case, and is never taken as a yes. Type `/new` before the next paper, because a long chat confuses a small model.

Esc stops what is running, and `/exit` closes the chat and OpenClaw. Send the same message again to go on with the case.

While a paper's code runs, the chat only says "running", which can take 30 minutes, and then again for the check. To see each step as it happens,
and what the code prints, open a second terminal:

```bash
bash openclaw/run.sh watch
```

```
hgcn-auto-20261223-062449
 1. Claim found: 93.79, in README.md line 160, under 'Link prediction': Cora (Test ROC-AUC=93.79):
 2. A person approved: Is this the right claim to check?
 3. Environment chosen: Python 3.11 with numpy<1.24, scikit-learn, torch, torchvision, networkx<3, scipy
 4. Attempt 1 failed: KeyError: 'DATAPATH'
 5. Environment changed: DATAPATH=/work/data
Attempt 2, 26 s: INFO:root:Epoch: 0505 lr: 0.01 train_loss: 0.3358 train_roc: 0.9948 train_ap: 0.9932 time: 0.0431s
```

For a prepared paper, auto mode asks nothing, so it also works in a script while `bash openclaw/run.sh gateway run` runs in another
terminal:

```bash
bash openclaw/run.sh agent --agent lead --message "Reproduce sgc in auto mode."
```

This uses its own config in `~/.paper-reproducer/openclaw` and leaves your `~/.openclaw` alone.

### Telegram (optional)

Create a bot with [@BotFather](https://t.me/BotFather), then:

```bash
cp .env.example .env                   # fill in the bot token and your own numeric user ID
python3 -m repro setup                 # should now say "telegram": "on"
bash openclaw/run.sh gateway run
```

Write to your bot as you would in the terminal. Approval questions arrive there with buttons, and an edit is shown as a diff. Only
your account can use the bot or approve, and the token stays in `.env`. This was tested against a stand-in for Telegram's server, with
messages and button presses from the owner and from a stranger, but not yet with a real bot.

| GPU memory | Model | Context |
| --- | --- | --- |
| 6 GB | `qwen3.5:4b` | 16K |
| 8 GB | `qwen3.5:4b` | 32K |
| 10 GB | `qwen3.5:9b` | 16K |
| 12 to 16 GB | `qwen3.5:9b` | 32K |
| 24 GB | `qwen3.6:27b` | 32K |
| 32 GB and up | `qwen3.6:35b` | 32K |

Only the 8 GB row was run on a real card of that size. `repro setup` checks the choice on yours, and steps down
if part of the model does not fit.

## Prepared papers

| Name | Claim | Shows |
| --- | --- | --- |
| `sgc` | 81.0% on Cora | Environment repair, then training from scratch |
| `whisper` | 4.26% word error rate | A notebook turned into a script |
| `resnet20` | 91.73% on CIFAR-10 | The approval question, because the paper's script needs an edit |
| `pygcn` | 81.5% on Cora | Code that runs but does not match the paper |
| `slicegpt-6b7` | Perplexity 11.90 | Pre-flight refusing what an 8 GB card cannot run |

The first run of `whisper` downloads 490 MB and that of `resnet20` 170 MB. CIFAR-10's server is slow, so allow 15 minutes.

They were chosen to show different things, and tried by hand before any agent ran them, so the results are not a success rate.
To prepare one yourself, write a claim file like [demos/sgc.json](demos/sgc.json). Then the command and the metric come from you,
not from an agent.

## Results

Every official run, on an 8 GB laptop GPU with `qwen3.5:4b`.

**Papers that came as a link.** The first runs showed faults in the harness. After those were fixed, all four papers were run once more:

| Paper | First run | Second run, on improved code | Claimed |
| --- | --- | --- | --- |
| `dgi` | Failed: the harness could not read the printed number | Reproduced: 81.79 | 82.3 ±1.2 |
| `gcnii` | Reproduced: 85.0, after a wrong suggestion was denied | Reproduced: 85.4 | 85.5 ±0.86 |
| `hgcn` | Reproduced: 93.98 | Reproduced: 93.985 | 93.79 ±0.938 |
| `tcn` | Not attempted: no result to check was found | No result: OpenClaw stopped the long run, a fault of this project's plugin | 3.07 ±0.031 |

The harness had been developed on `hgcn`, and was changed because of the other three before their second run. So the second runs show that those faults are
gone, and little about papers that nobody has tried.

**New papers, picked by a rule.** So three more were picked by a rule that was [published before they ran](samples/README.md#papers-picked-by-a-rule). Each got
one try. The scout's own suggestion was wrong twice and missing once, so each time the scout was told once what to check:

| Paper | Verdict | Measured | Claimed |
| --- | --- | --- | --- |
| `graphmae` | Failed: a package it asks for can no longer be built | none | 84.2 ±0.84 |
| `s-vae` | Did not match. The repo's example trains for one epoch only | -142.3 | -108.43 ±1.084 |
| `dual-contrastive-learning` | Reproduced, at the first attempt | 92.31 | 92.40 ±0.924 |

After these, `tcn` was run once more, because its second run had been cut off. It did not match: a loss of 2.97, claimed 3.07 ±0.031. That is better than the paper, and still a miss.

In all these runs of papers from a link Claude, and not a person, answered the claim question. The harness was changed again after them, because of what they showed.

**One more paper, run by the author.** [GRACE](samples/README.md#grace-run-by-the-author) took two runs in step mode. The first ended early, because the scout wrote 0.832 for the paper's 83.2.
The second ended as reproduced, but it had compared the paper's accuracy with macro F1. The right score of the same two offline runs is 84.08, claimed 83.2 ±1.0, so it is within the gap as
well. The harness did not catch either mistake then, and does now.

**Prepared papers**, in auto mode unless it says step mode:

| Paper | Verdict | Measured | Claimed |
| --- | --- | --- | --- |
| `sgc` | Reproduced | 81.03 | 81.0 ±0.5 |
| `pygcn` | Did not match | 82.97 | 81.5 ±0.5 |
| `resnet20` | Failed, because auto mode refuses the edit it needs | none | 91.73 ±0.1 |
| `resnet20`, step mode, first run | Failed: the person said no to the final check | none | 91.73 ±0.1 |
| `resnet20`, step mode, second run | Reproduced, after a person approved the edit | 91.73 | 91.73 ±0.1 |
| `slicegpt-6b7` | Not attempted, because it does not fit the GPU | none | 11.90 ±0.12 |
| `whisper`, first run | Failed: out of attempts, one package short | none | 4.26 ±0.1 |
| `whisper`, second run, on improved code | Reproduced | 4.28 | 4.26 ±0.1 |

In the two step mode runs the author of this project answered every question, and not Claude.

[samples/](samples/README.md) has the full record of each run and what these results do and do not show.

## Tests

```bash
bash tests/run.sh           # rules and flow, no GPU or Docker needed
python3 bench/run.py        # can your local model do the agents' jobs?
```

## Licence

[MIT](LICENSE). The papers' own repos keep their own licences.
