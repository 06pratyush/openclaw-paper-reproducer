# Contributing

Thank you for looking at this. You do not need to write code to help, and small things count. Please be kind to each other here.

- [Run a paper and tell us](#run-a-paper-and-tell-us): no code, and the most useful
- [Report a fault](#report-a-fault)
- [Prepare a paper](#prepare-a-paper): one small JSON file
- [Change the code or the texts](#change-the-code-or-the-texts)
- [What would help most](#what-would-help-most)

## Run a paper and tell us

Pick a paper that you know well, because then you can judge the answer. Run it, and fill in the form **[I tried a paper](https://github.com/06pratyush/openclaw-paper-reproducer/issues/new?template=paper-report.yml)**. It takes two minutes.

Failed runs are welcome, and mostly more useful than good ones. Please also say which GPU you have: so far, only an 8 GB card has been tried.

The form asks for the report of your run. It is in `~/.paper-reproducer/runs/<your run>/case/report.md`. Read it before you post it. Apart from the name of your GPU, nothing about your computer should be in it.

[See what others have tried](https://github.com/06pratyush/openclaw-paper-reproducer/issues?q=label%3Apaper-report).

## Report a fault

Use the form **[Something is broken](https://github.com/06pratyush/openclaw-paper-reproducer/issues/new?template=bug.yml)**. It asks what you wrote, what happened, and what `repro doctor` says about your computer.

If you found a way for an agent or a paper's code to change a verdict, or to get out of its container, please leave the details out of the public issue. Only say that you found something, and we will agree on a private way to talk.

## Prepare a paper

A prepared paper needs no agent to find the claim. A person wrote down the command, the number and the way to read it. The five that we have are in [`demos/`](demos).

1. Copy [`demos/sgc.json`](demos/sgc.json) to `demos/<name>.json`, and put the same name into `id`. It is what people will type.
2. Fill it in:
   - `title` and `paper`: its name, and a link to it.
   - `repo` and `commit`: the authors' code, and the full 40-character hash of one commit.
   - `command`: what prints the result. If the code takes a random seed, write `{seed}` in its place.
   - `value` and `tolerance`: the claimed number and the allowed gap, both in quotes. `source` says where the number stands.
   - `metric.pattern`: a regular expression that finds the number in the output, with one pair of brackets around it. It has to match exactly once. `scale` is 100 if the code prints 0.81 for 81%.
   - `runs` and `deterministic`: how often the final check runs, and whether every run must give the same number.
   - `eval_files`: the files that compute the score.
   - `needs`: the memory and the downloads that it needs, so that a computer that is too small can say no at once.
3. Run the tests. They check the file, and that it does not give the answer away.
4. Run it, in both modes if you can.
5. Open a pull request, and paste the report into it, whatever it says.

[`demos/whisper.json`](demos/whisper.json) shows how to use a notebook and large downloads.

## Change the code or the texts

For something small, such as a typo or a clear fault, just open a pull request. For something larger, please open an issue first, so that nobody works for nothing.

1. Fork the repo, clone your fork, and make a branch.
2. Make your change.
3. Run the tests. They take less than a minute, and need no GPU, Docker or OpenClaw:

   ```bash
   bash tests/run.sh
   ```

4. Check the style: `pip install ruff`, then `ruff check`.
5. If you changed what an agent is told, in `openclaw/agents/` or in what a tool answers, see whether a real local model still does its job. This one needs your GPU:

   ```bash
   python3 bench/run.py
   ```

6. Open a pull request against `main`. The tests run there again by themselves.

### Where things are

- [`openclaw/agents/`](openclaw/agents): what each of the five agents is told
- [`openclaw/config.json`](openclaw/config.json): which tools they get
- [`plugin/index.ts`](plugin/index.ts): the OpenClaw plugin. It asks the user, and passes everything else on to the harness
- [`harness/repro/`](harness/repro): the Python harness, where all the rules live. It only uses Python's own library
  - `claims.py` finds and checks what can be compared
  - `guard.py` judges edits
  - `runs.py` does the attempts and the final check
  - `verdict.py` compares the numbers
  - `tools.py` is what the agents talk to
- [`tests/`](tests): the rules as tests
- [`samples/`](samples): the records of our official runs

### What a change must keep

- **No agent can decide a verdict**, change the claim, or approve anything.
- **A person confirms the claim.** Edits to a paper's code need a person too.
- **The final check has no network** and starts from a clean copy.
- **Records stay as they are.** The files in `samples/` are never changed, also when they look bad for us.
- **Results are told in full.** Say who answered the questions, and do not turn a few chosen papers into a success rate.

A small local model does the talking here, so a fact in a tool's answer mostly helps more than another rule in a prompt.

### Using AI

That is fine, and this project was built with the help of an AI too. Please say so in the pull request, read what you send, and run the tests yourself.

## What would help most

- Runs on cards with 6, 12, 16 or 24 GB
- Papers from other fields than graph learning, where more than half of ours are from
- A try of the Telegram setup with a real bot
- Repos with Git submodules, which do not work yet
- DGL on the GPU, which `graphmae` needs

By sending a change, you agree that it is published under this project's [MIT licence](LICENSE).
