# Paper Reproducer

Send one message, and a team of local [OpenClaw](https://openclaw.ai) agents gets a machine learning
paper's code running on your own GPU, repairs what broke, and tells you whether the published number
holds up. No cloud model is involved.

The agents never decide whether it worked. A separate script re-runs the repaired code from a clean
checkout with the network off, and that script writes the verdict.

## How it works

```
you ── OpenClaw Gateway ── lead ──spawns── reader / fixer / reporter
              │                    (no shell, no file access)
              │ plugin: 9 tools + the approval question
              ▼
        repro harness (Python) ── Ollama, unloaded while an experiment uses the GPU
              │
    ┌─────────┴──────────┐
 attempt container    check container
 network on           network off, cache read-only
```

1. **Pre-flight.** Does it fit this GPU, memory and disk? If not, it stops before downloading anything.
2. **Reader** reads the repo and submits a Python version and package list.
3. **Attempt.** The harness builds a container and runs the paper's command.
4. **Fixer** reads the error and submits one fix. Steps 3 and 4 repeat, up to 6 attempts.
5. **Check.** The harness runs the command again offline, 2 or 3 times, and compares the result with the claim.
6. **Reporter** explains what happened. The numbers and the verdict come from the harness.

| Mode | What you decide |
| --- | --- |
| `step` | You approve every run. If the paper's code has to be edited, you see every changed line first |
| `auto` | Nothing. An edit that could change the result is refused, and the case ends as failed |

## What keeps the verdict honest

- The claim, command, metric pattern and tolerance are frozen and hashed before the first run.
- Agents get no shell. They can only submit package names and small text edits, and the harness judges each one.
- Only an edit that changes where a name is imported from passes by itself. Everything else needs you.
- An approval covers one exact state of the case. Any change after it needs a new one.
- An edit you refuse is not asked again, and the third refusal ends the case as failed.
- An edit that contains the claimed number is refused.
- Large downloads are checked against a SHA-256 that is part of the claim.
- The metric must appear exactly once in the output. Better than claimed is still a miss.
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

When the bottom of the chat says `gateway connected | idle`, type `Reproduce sgc in step mode.` Approval questions appear in
the chat. **Deny** is preselected: press ↑ and Enter to allow. A question that nobody answers within 10 minutes ends the case,
and is never taken as a yes. `/exit` closes the chat and stops OpenClaw.

Auto mode asks nothing. You can type it in the chat too, or use it in a script while `bash openclaw/run.sh gateway run` runs in
another terminal:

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

## Papers

| Name | Claim | Shows |
| --- | --- | --- |
| `sgc` | 81.0% on Cora | Environment repair, then training from scratch |
| `whisper` | 4.26% word error rate | A notebook turned into a script |
| `resnet20` | 91.73% on CIFAR-10 | The approval question, because the paper's script needs an edit |
| `pygcn` | 81.5% on Cora | Code that runs but does not match the paper |
| `slicegpt-6b7` | Perplexity 11.90 | Pre-flight refusing what an 8 GB card cannot run |

The first run of `whisper` downloads 490 MB and that of `resnet20` 170 MB. CIFAR-10's server is slow, so allow 15 minutes.

They were chosen to show different things, and tried by hand before any agent ran them, so the results are not a success rate.
To add one, write a claim file like [demos/sgc.json](demos/sgc.json). The command and metric come from you, not from an agent.

## Results

Every official run in auto mode, on an 8 GB laptop GPU with `qwen3.5:4b`:

| Paper | Verdict | Measured | Claimed |
| --- | --- | --- | --- |
| `sgc` | Reproduced | 81.03 | 81.0 ±0.5 |
| `pygcn` | Did not match | 82.97 | 81.5 ±0.5 |
| `resnet20` | Failed, because auto mode refuses the edit it needs | none | 91.73 ±0.1 |
| `slicegpt-6b7` | Not attempted, because it does not fit the GPU | none | 11.90 ±0.12 |
| `whisper`, first run | Failed: out of attempts, one package short | none | 4.26 ±0.1 |
| `whisper`, second run, on improved code | Reproduced | 4.28 | 4.26 ±0.1 |

[samples/](samples/README.md) has the full record of each run and what these results do and do not show.

## Tests

```bash
bash tests/run.sh           # rules and flow, no GPU or Docker needed
python3 bench/run.py        # can your local model do the agents' jobs?
```

## Licence

[MIT](LICENSE). The papers' own repos keep their own licences.
