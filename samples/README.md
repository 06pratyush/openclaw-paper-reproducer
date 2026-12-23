# Official runs

Every official run is here, whatever came out. All of them ran on a laptop with an 8 GB RTX 4060, from a fresh clone, with the agents on `qwen3.5:4b`.

## Papers that came as a link

23 December 2026. Nobody had prepared a claim for these four. Each run started with one message, `Reproduce <link> in auto mode.`, and an agent looked for a
result to check. The first runs showed faults in the harness. After those were fixed, all four were run once more.

**Who confirmed the claims.** The reports say "confirmed by a person". In these runs it was Claude, the AI that helped to build this project, by a rule
written down beforehand: allow a suggestion if its command, number and label belong to the same experiment. Otherwise deny it, and say once what to check instead.

### First runs

| Case | Commit | Verdict | Measured | Claimed | Attempts | Start to verdict |
| --- | --- | --- | --- | --- | --- | --- |
| [`dgi`](dgi-auto/report.md) | `9f28f46` | Failed | not read | 82.3 ±1.2 | 2 | 205 s |
| [`gcnii`](gcnii-auto/report.md) | `9f28f46` | Not attempted | none | 85.5 | 0 | 45 s |
| [`gcnii`, told what to check](gcnii-auto-2/report.md) | `9f28f46` | Reproduced | 85.0 | 85.5 ±0.86 | 1 | 567 s |
| [`tcn`](tcn-auto/report.md) | `9f28f46` | Not attempted | none | none found | 0 | 60 s |
| [`tcn`, told what to check](tcn-auto-2/report.md) | `9f28f46` | Not attempted | none | none found | 0 | 50 s |
| [`hgcn`](hgcn-auto/report.md) | `9f28f46` | Reproduced | 93.98 | 93.79 ±0.938 | 2 | 427 s |

- **`dgi`.** The agents repaired an import and the code ran, but it prints its result as `tensor([0.8061])`, and the harness could not read that. This is a
  fault of the harness. Read correctly, 80.61 is below what was allowed.
- **`gcnii`.** The first suggestion paired the number for 64 layers with a script that trains 128, so it was denied.
- **`tcn`.** The numbers are only in the paper, and the harness had left that table out of what the agent saw. The second time, the number that it was told got
  lost between two agents. Both are faults of the harness.
- **`hgcn`** is not a new paper: the harness was developed on it. Its report ends with "the allowed gap of 0.19". That is wrong. The gap was 0.19, and 0.938 was allowed.

### Second runs

Announced [before they started](https://github.com/06pratyush/openclaw-paper-reproducer/commit/1c7ecfe), and all from that commit.

| Case | Commit | Verdict | Measured | Claimed | Attempts | Start to verdict |
| --- | --- | --- | --- | --- | --- | --- |
| [`dgi`](dgi-auto-2/report.md) | `1c7ecfe` | Reproduced | 81.79 | 82.3 ±1.2 | 2 | 201 s |
| [`gcnii`](gcnii-auto-3/report.md) | `1c7ecfe` | Reproduced | 85.4 | 85.5 ±0.86 | 1 | 492 s |
| [`hgcn`](hgcn-auto-2/report.md) | `1c7ecfe` | Reproduced | 93.985 | 93.79 ±0.938 | 2 | 288 s |
| [`tcn`](tcn-auto-3/report.md) | `1c7ecfe` | Not attempted | none | 0.1767 | 0 | 41 s |
| `tcn`, told what to check | `1c7ecfe` | No result: cut off after 14 minutes | none | 3.07 ±0.031 | | |

- **They say little about papers that nobody has tried**, because the harness was changed for these very papers before they were run again.
- **`dgi`** sets no random seed, so its result moves. The four times it ran on this laptop it gave 80.6, 81.2, 82.0 and 81.5. All are below the paper's 82.3,
  and the first one is outside the allowed gap. The verdict rests on the last two.
- **`tcn`.** The first suggestion was wrong and was denied: 0.1767 is the error of always guessing 1, and not a result of the network. Told what to check, the
  number now arrived. But the second message named no mode, and the case went on in step mode. Claude also allowed the runs that step mode asks about.
- **`tcn`, cut off.** OpenClaw takes a tool that says nothing for 15 minutes for a stuck one, and stops it. Our plugin gave no sign of life while a paper's code ran, so
  no run of more than 15 minutes could ever finish. No earlier paper had needed that long. This is a fault of this project.

### Papers picked by a rule

Announced here before they start. The runs above say little about papers that nobody has tried, so three more were picked, by a rule that was written down before
anyone looked:

- GitHub's search for a topic, sorted by stars: `topic:<topic> arxiv in:readme language:Python size:<20000 stars:>100`.
- From each list, the first repo that is the authors' own code for one paper and seems to fit the conditions in our README, judged only by its front page and its
  file names. Its code was neither opened nor run for this project.
- Each one is run once in auto mode, with `Reproduce <link> in auto mode.`, from the commit that adds this announcement. Claude answers the question about the claim, as
  above. The harness is not changed between them, and every record is added here, whatever it shows.

| Topic | Picked | Passed over |
| --- | --- | --- |
| `graph-neural-networks` | [GraphMAE](https://github.com/THUDM/GraphMAE), 11th in the list | Lists of papers, libraries, and two with large data |
| `variational-autoencoder` | [S-VAE](https://github.com/nicola-decao/s-vae-pytorch), 3rd | A collection, and one that is not the authors' own code |
| `text-classification` | [Dual Contrastive Learning](https://github.com/hiyouga/Dual-Contrastive-Learning), 16th | Lists, toolkits, unofficial code, and two that need data or models fetched by hand |
| `time-series-forecasting` | None of 22 | The authors' own code there needs data fetched by hand, or a 7B language model. The rest are libraries, pretrained models and unofficial copies |

After them, `tcn` is run again, because its second run was cut off.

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
