<h1 align="center">Paper Reproducer</h1>

<p align="center">
  <b>Send a link to a machine learning paper. Local <a href="https://openclaw.ai">OpenClaw</a> agents get its code running on your GPU,<br>
  and a script tells you whether the published number holds up.</b>
</p>

<p align="center">
  <a href="https://github.com/06pratyush/openclaw-paper-reproducer/actions/workflows/tests.yml"><img src="https://github.com/06pratyush/openclaw-paper-reproducer/actions/workflows/tests.yml/badge.svg" alt="Tests"></a>
  <img src="https://img.shields.io/badge/OpenClaw-2026.12.17-e5484d" alt="OpenClaw 2026.12.17">
  <img src="https://img.shields.io/badge/model-local,%20with%20Ollama-6e56cf" alt="A local model, with Ollama">
  <img src="https://img.shields.io/badge/tested%20on-8%20GB%20GPU-76b900" alt="Tested on an 8 GB GPU">
  <a href="LICENSE"><img src="https://img.shields.io/badge/licence-MIT-0969da" alt="MIT licence"></a>
</p>

<p align="center">
  <a href="#set-up">Set up</a> ·
  <a href="#try-your-own-paper">Your own paper</a> ·
  <a href="#results-so-far">Results</a> ·
  <a href="#how-it-works">How it works</a> ·
  <a href="CONTRIBUTING.md">Contribute</a>
</p>

<p align="center">
  <img src="assets/demo.svg" width="760" alt="The user writes: Reproduce resnet20 in step mode. The live view then lists eight steps. The first attempt fails, a person approves an edit, the second attempt works, and the result is 91.73, the same as the README of the code claims.">
  <br>
  <sub>The live view of <a href="samples/resnet20-step-2/report.md">a real run</a>. The colours were added.</sub>
</p>

## What you get

Research code gets old. Packages move on, an import breaks, a step is missing from the README. This project does the tedious part, and then tells you plainly what came out.

- **You only send a link.** GitHub or arXiv. There is nothing to configure.
- **All on your own computer.** The agents use a local model, and the paper's code runs in Docker. No API key, no cloud model.
- **No agent decides the result.** Agents can only suggest things. A script runs the repaired code again, offline, and compares the numbers.
- **You stay in charge.** You confirm which result is checked. In step mode, you also see every changed line before it runs.
- **Nothing is hidden.** Every run leaves a report with each attempt, package and edit, also when it fails.

## Set up

You need

- Linux, or Windows with WSL2
- an NVIDIA GPU with at least 6 GB of memory
- [Docker](https://docs.docker.com/engine/install/) with the [NVIDIA container toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html), [Ollama](https://ollama.com/download), and Python 3.11 or newer
- 40 GB of free disk space

```bash
git clone https://github.com/06pratyush/openclaw-paper-reproducer.git ~/openclaw-paper-reproducer
cd ~/openclaw-paper-reproducer
bash install.sh
bash openclaw/run.sh chat
```

`install.sh` first checks your computer, and says what is missing and how to get it. Then it downloads OpenClaw and a model that fits your GPU. It needs no root rights, and an OpenClaw that you already use stays as it is.

When the bottom of the chat says `gateway connected | idle`, type:

> Reproduce sgc in auto mode.

`sgc` is the quickest of [five papers that come prepared](guide/using.md#prepared-papers). The first run downloads PyTorch, so give it time. After that, it took [a minute and a half](samples/README.md#prepared-papers) on a laptop.

**New to WSL, another GPU, Telegram, or no installer?** See [the setup guide](guide/setup.md).

## Try your own paper

> Reproduce https://github.com/PetarV-/DGI in step mode.

An agent looks for a result that can be checked. Before anything runs, you get a question like this:

```
Code: github.com/PetarV-/DGI
Run (not in the README): python execute.py
Default in the code: dataset cora, nb_epochs 10000
Must give: 82.3, give or take 1.2 (twice the authors' own ±0.6)
Read from: the last number printed after "Average accuracy:"
Found in: PAPER.txt line 124, under 'Table 2: Summary of results in terms of classification accur', column 'Transductive / Cora': DGI (ours) | 82.3 ± 0.6% | ...
Paper: Deep Graph Infomax
```

**Read it before you allow it.** The agent is a small model, and the harness catches only some of its mistakes. Ask yourself:

1. Do the number and the command belong to the same experiment?
2. Do both mean the same kind of score? Accuracy is not macro F1.
3. Does the command train for as long as the paper did? Some examples stop after one epoch.

If not, deny it, and you are asked what to check instead. **Deny** is preselected: press ↑ and Enter to allow.

You can also say what to check from the start:

> Reproduce https://github.com/chennnM/GCNII in auto mode. Check the 73.4 on Citeseer. The command is:
> python -u train.py --data citeseer --layer 32 --hidden 256 --lamda 0.6 --dropout 0.7 --test

**It works when** the code is Python, public on GitHub, and prints a result that the README or the paper reports. The code has to get its data by itself, and one run must take less than 30 minutes on your GPU.

**It cannot** log in anywhere, accept a licence for a dataset, or use more than one GPU, and some old code is beyond repair. Then you are told so, with the reason. [More about the two modes and the limits](guide/using.md).

## Results so far

The last official run of each paper, on a laptop with an 8 GB RTX 4060 and the model `qwen3.5:4b`. Click a verdict to see its record.

| Paper | Verdict | Measured | Claimed, and the allowed gap |
| --- | --- | --- | --- |
| **Sent as a link** | | | |
| `dgi` | [Reproduced](samples/dgi-auto-2/report.md) | 81.79 | 82.3 ±1.2 |
| `gcnii` | [Reproduced](samples/gcnii-auto-3/report.md) | 85.4 | 85.5 ±0.86 |
| `hgcn` | [Reproduced](samples/hgcn-auto-2/report.md) | 93.985 | 93.79 ±0.938 |
| `dual-contrastive-learning` | [Reproduced](samples/dual-contrastive-learning-auto-2/report.md) | 92.31 | 92.40 ±0.924 |
| `grace`, step mode | [Reproduced](samples/grace-step-2/report.md), but [the wrong score was compared](samples/grace-step-2/NOTE.md) | 82.9 | 83.2 ±1.0 |
| `tcn` | [Did not match](samples/tcn-auto-4/report.md): better than the paper | 2.97 | 3.07 ±0.031 |
| `s-vae` | [Did not match](samples/s-vae-pytorch-auto-2/report.md): the repo's example trains for one epoch only | -142.3 | -108.43 ±1.084 |
| `graphmae` | [Failed](samples/graphmae-auto-2/report.md): a package that it asks for can no longer be built | none | 84.2 ±0.84 |
| **Prepared by us** | | | |
| `sgc` | [Reproduced](samples/sgc-auto/report.md) | 81.03 | 81.0 ±0.5 |
| `whisper` | [Reproduced](samples/whisper-auto-2/report.md) | 4.28 | 4.26 ±0.1 |
| `resnet20`, step mode | [Reproduced](samples/resnet20-step-2/report.md) | 91.73 | 91.73 ±0.1 |
| `pygcn` | [Did not match](samples/pygcn-auto/report.md): better than the paper | 82.97 | 81.5 ±0.5 |
| `slicegpt-6b7` | [Not attempted](samples/slicegpt-6b7-auto/report.md): too large for this GPU | none | 11.90 ±0.12 |

Better than the paper is still a miss, because then the paper's number is not the one that the code gives.

**These results are no success rate.** Please keep in mind:

- **Many papers needed more than one run.** Some runs failed because of faults in this project, which were then fixed. Others ended because the agent's suggestion was wrong and was turned down.
- **Most papers were our choice.** The prepared ones were picked to show different outcomes, and this project was improved with the help of most others. Only `graphmae`, `s-vae` and `dual-contrastive-learning` were new to it, [picked by a rule](samples/README.md#papers-picked-by-a-rule). Three are too few to say how often it works.
- **An AI answered the question for most links.** Claude, which helped to build this project, confirmed what to check for every link except GRACE. For `s-vae`, that yes was wrong. The author answered for GRACE and `resnet20`.
- **GRACE compared two different scores,** the paper's accuracy with macro F1. The accuracy of the same two runs is 84.08, which is within the gap too. The harness did not warn then, and does now.

[All 28 records, and what went wrong in each](samples/README.md).

## How it works

```mermaid
flowchart TD
    link(["You send a link"]):::you --> scout["Scout finds a result to check"]:::agent
    scout --> confirm(["You confirm it, or say what to check"]):::you
    confirm --> reader["Reader works out the packages"]:::agent
    reader --> run["Harness runs the code in a container"]:::script
    run -- "it crashes" --> fixer["Fixer suggests one repair"]:::agent
    fixer --> allow(["You decide, if it edits the code"]):::you
    allow --> run
    run -- "it works" --> check["Harness runs it again, offline, and compares"]:::script
    check --> verdict["Verdict and report"]:::script
    classDef you fill:#0969da,stroke:#0969da,color:#ffffff
    classDef agent fill:#6e56cf,stroke:#6e56cf,color:#ffffff
    classDef script fill:#1a7f37,stroke:#1a7f37,color:#ffffff
```

**Blue is you. Purple is an agent,** which can only suggest things. A fourth one, the lead, talks to you and sends the others out, and a fifth explains the result. **Green is the harness,** a plain Python script. It checks every suggestion, and only it can write the verdict.

- **The goal cannot move.** The result, the command and the allowed gap are frozen before the first run. The gap is twice the ± that the authors give, or 1% of the number if that is more.
- **Agents have no shell and cannot open files themselves.** They submit package names, a few harmless settings and small text edits. The harness judges each one.
- **Edits to the paper's code need your yes,** except one that only changes where a name is imported from. Auto mode does not ask about edits, so it refuses every other one.
- **No result disappears.** Starting another paper early is recorded as abandoned, not deleted.

[Every step and every rule](guide/how-it-works.md).

## For OpenClaw builders

This is one plugin, five agents and a small model that needs clear guidance. Some of it may save you time in your own project:

- **Ask a person before a tool runs.** The plugin puts an approval question in front of a tool call, and the answer counts only for exactly what was shown. See `before_tool_call` in [`plugin/index.ts`](plugin/index.ts).
- **Let a tool run for longer than 15 minutes.** OpenClaw takes a tool that says nothing for that long for a stuck one, and stops it. Calling `onUpdate` once a minute prevents that.
- **Put the next step last in a tool's answer.** We replayed one real moment again and again. The small model said nothing to the user in 12 of 24 tries. With the instruction at the end it was 2 of 24, and with "the user is waiting for it" added, 0 of 30.
- **Catch the silence that is left.** An agent can answer `NO_REPLY`, and then the user sees nothing. The plugin notices, and reminds the agent once.
- **Leave the user's own OpenClaw alone.** [`openclaw/run.sh`](openclaw/run.sh) keeps this project's config and state in its own folder.

## Contributing

You can help without writing code: **run a paper that you know, and [tell us what came out](https://github.com/06pratyush/openclaw-paper-reproducer/issues/new?template=paper-report.yml).** Failed runs are the most useful ones. So are other GPUs, because only an 8 GB card has been tried so far.

Found a fault, or want to change something? [CONTRIBUTING.md](CONTRIBUTING.md) shows how. And if this project is useful to you, a star helps others to find it.

## Licence

[MIT](LICENSE). The papers' own repos keep their own licences.
