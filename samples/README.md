# Official runs

22 December 2026, from a fresh clone on a laptop with an 8 GB RTX 4060. The agents ran on `qwen3.5:4b`. Each run started with
one message, `Reproduce <name> in auto mode.` Every official run is here, whatever came out.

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

- These papers are not a random sample. They were chosen to show different outcomes, and the harness and prompts were developed
  on the same five. The results are not a success rate, and say little about papers the agents have not seen.
- Docker layers, datasets and models were mostly on the machine already. A first run takes longer. The second `whisper` run had to
  download PyTorch again after it added FFmpeg.
- "In short" at the end of each report was written by the local model and is published unedited. Everything above it comes from the harness.

## Files

- `report.md`: the verdict, the environment, every step, and any edit
- `run.json`: the frozen claim, the exact packages and the measured values
- `attempts.jsonl`: every event with its time

`repro publish <case>` writes these. It leaves out the GPU's serial number and never replaces a published case.
