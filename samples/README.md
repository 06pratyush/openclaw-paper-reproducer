# Official runs

Every official run is here, whatever came out. All of them ran on a laptop with an 8 GB RTX 4060, from a fresh clone, with the agents on `qwen3.5:4b`.

## Papers that came as a link

23 December 2026. Nobody had prepared a claim for these four. Each run started with one message, `Reproduce <link> in auto mode.`, and an agent looked for a
result to check.

| Case | Commit | Verdict | Measured | Claimed | Attempts | Start to verdict |
| --- | --- | --- | --- | --- | --- | --- |
| [`dgi`](dgi-auto/report.md) | `9f28f46` | Failed | not read | 82.3 ±1.2 | 2 | 205 s |
| [`gcnii`](gcnii-auto/report.md) | `9f28f46` | Not attempted | none | 85.5 | 0 | 45 s |
| [`gcnii`, told what to check](gcnii-auto-2/report.md) | `9f28f46` | Reproduced | 85.0 | 85.5 ±0.86 | 1 | 567 s |
| [`tcn`](tcn-auto/report.md) | `9f28f46` | Not attempted | none | none found | 0 | 60 s |
| [`tcn`, told what to check](tcn-auto-2/report.md) | `9f28f46` | Not attempted | none | none found | 0 | 50 s |
| [`hgcn`](hgcn-auto/report.md) | `9f28f46` | Reproduced | 93.98 | 93.79 ±0.938 | 2 | 427 s |

- **Who confirmed the claims.** The reports say "confirmed by a person". In these runs it was Claude, the AI that helped to build this project, by a rule
  written down beforehand: allow a suggestion if its command, number and label belong to the same experiment. Otherwise deny it, and say once what to check instead.
- **`dgi`.** The agents repaired an import and the code ran, but it prints its result as `tensor([0.8061])`, and the harness could not read that. This is a
  fault of the harness. Read correctly, 80.61 is below what was allowed.
- **`gcnii`.** The first suggestion paired the number for 64 layers with a script that trains 128, so it was denied.
- **`tcn`.** The numbers are only in the paper, and the harness had left that table out of what the agent saw. The second time, the number that it was told got
  lost between two agents. Both are faults of the harness.
- **`hgcn`** is not a new paper: the harness was developed on it. Its report ends with "the allowed gap of 0.19". That is wrong. The gap was 0.19, and 0.938 was allowed.

**What comes next**, written before it happened: these faults are now fixed, and all four papers are run once more with the same message. Those records are
added here, whatever they show.

## Prepared papers

22 December 2026. These five come with a claim file. Each run started with `Reproduce <name> in auto mode.`

| Case | Commit | Verdict | Measured | Claimed | Attempts | Start to verdict |
| --- | --- | --- | --- | --- | --- | --- |
| [`sgc`](sgc-auto/report.md) | `c47ccc2` | Reproduced | 81.03 | 81.0 ±0.5 | 2 | 87 s |
| [`pygcn`](pygcn-auto/report.md) | `c47ccc2` | Did not match | 82.97 | 81.5 ±0.5 | 1 | 58 s |
| [`resnet20`](resnet20-auto/report.md) | `c47ccc2` | Failed | none | 91.73 ±0.1 | 1 | 61 s |
| [`slicegpt-6b7`](slicegpt-6b7-auto/report.md) | `c47ccc2` | Not attempted | none | 11.90 ±0.12 | 0 | under 1 s |
| [`whisper`](whisper-auto/report.md) | `c47ccc2` | Failed | none | 4.26 ±0.1 | 6 | 342 s |
| [`whisper`, second run](whisper-auto-2/report.md) | `af52112` | Reproduced | 4.28 | 4.26 ±0.1 | 4 | 1046 s |

- **`resnet20`** is meant to fail in auto mode: the paper's evaluation script needs an edit, and auto mode refuses such edits.
- **`pygcn`** ran cleanly three times, with 83.4, 84.1 and 81.4. The mean is above the claim by more than the allowed gap, which counts as a miss.
- **`whisper`, first run,** was expected to be reproduced. The agents lost three attempts on installs that failed, then added
  what was missing one package at a time, and ran out of attempts with only FFmpeg left to add. Its report says that adding
  FFmpeg "was" the fix. That is wrong: nobody added it.
- **`whisper`, second run.** The three failed installs were the harness's fault: Python 3.9 and 3.10 come with an old pip that rejects a
  package PyTorch needs. After that was fixed, `whisper` was the only paper that was run again. This time the agents picked Python 3.11, which was
  never affected, so the better result is partly luck. Its report calls the number a "BLEU score". It is the word error rate.

## How to read this

- None of these papers is a random sample. The prepared ones were chosen to show different outcomes, and the harness and prompts were developed on them. The
  four links were picked before their first run. `dgi` and `gcnii` had never been opened, for `tcn` the harness had once listed the commands, and `hgcn` had been
  used in development. The results are not a success rate.
- Docker layers, datasets and models were mostly on the machine already. A first run takes longer. The second `whisper` run had to
  download PyTorch again after it added FFmpeg.
- "In short" at the end of each report was written by the local model and is published unedited. Everything above it comes from the harness.

## Files

- `report.md`: the verdict, the environment, every step, and any edit
- `run.json`: the frozen claim, the exact packages and the measured values
- `attempts.jsonl`: every event with its time

`repro publish <case>` writes these. It leaves out the GPU's serial number and never replaces a published case.
