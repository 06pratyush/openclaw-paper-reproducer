# Official runs

Every official run is here, whatever came out. All of them ran on a laptop with an 8 GB RTX 4060, from a clean clone, with the agents on `qwen3.5:4b`.

## Papers that came as a link

23 December 2026. Nobody had prepared a claim for these papers. Each run started with one message, `Reproduce <link> in auto mode.`, and an agent looked for a
result to check. The first runs of four papers showed faults in the harness. After those were fixed, the four were run once more, and then
[three new ones](#papers-picked-by-a-rule).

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
| [`tcn`, told what to check](tcn-step/report.md) | `1c7ecfe` | No result: cut off after 14 minutes | none | 3.07 ±0.031 | | |

- **They say little about papers that nobody has tried**, because the harness was changed for these very papers before they were run again.
- **`dgi`** sets no random seed, so its result moves. The four times it ran on this laptop it gave 80.6, 81.2, 82.0 and 81.5. All are below the paper's 82.3,
  and the first one is outside the allowed gap. The verdict rests on the last two.
- **`tcn`.** The first suggestion was wrong and was denied: 0.1767 is the error of always guessing 1, and not a result of the network. Told what to check, the
  number now arrived. But the second message named no mode, and the case went on in step mode. Claude also allowed the runs that step mode asks about.
- **`tcn`, cut off.** OpenClaw takes a tool that says nothing for 15 minutes for a stuck one, and stops it. Our plugin gave no sign of life while a paper's code ran, so
  no run of more than 15 minutes could ever finish. No earlier paper had needed that long. This is a fault of this project. Its report says "abandoned", because
  the next paper was started before this case had an end.

### Papers picked by a rule

The runs above say little about papers that nobody has tried, so three more were picked, by a rule that was written down before anyone looked, and
[announced before they started](https://github.com/06pratyush/openclaw-paper-reproducer/commit/ce59db0):

- GitHub's search for a topic, sorted by stars: `topic:<topic> arxiv in:readme language:Python size:<20000 stars:>100`.
- From each list, the first repo that is the authors' own code for one paper and seems to fit the conditions in our README, judged only by its front page and its
  file names. Its code was neither opened nor run for this project.
- Each one is run once in auto mode, with `Reproduce <link> in auto mode.`, from the commit with the announcement. Claude answers the question about the claim, as
  above. The harness is not changed between them, and every record is added here, whatever it shows.

| Topic | Picked | Passed over |
| --- | --- | --- |
| `graph-neural-networks` | [GraphMAE](https://github.com/THUDM/GraphMAE), 11th in the list | Lists of papers, libraries, and two with large data |
| `variational-autoencoder` | [S-VAE](https://github.com/nicola-decao/s-vae-pytorch), 3rd | A collection, and one that is not the authors' own code |
| `text-classification` | [Dual Contrastive Learning](https://github.com/hiyouga/Dual-Contrastive-Learning), 16th | Lists, toolkits, unofficial code, and two that need data or models fetched by hand |
| `time-series-forecasting` | None of 22 | The authors' own code there needs data fetched by hand, or a 7B language model. The rest are libraries, pretrained models and unofficial copies |

After them, `tcn` was run again, because its second run was cut off.

| Case | Commit | Verdict | Measured | Claimed | Attempts | Start to verdict |
| --- | --- | --- | --- | --- | --- | --- |
| [`graphmae`](graphmae-auto/report.md) | `ce59db0` | Not attempted | none | 84.2 ±0.84 | 0 | 53 s |
| [`graphmae`, told what to check](graphmae-auto-2/report.md) | `ce59db0` | Failed | none | 84.2 ±0.84 | 6 | 340 s |
| [`s-vae`](s-vae-pytorch-auto/report.md) | `ce59db0` | Not attempted | none | none found | 0 | 57 s |
| [`s-vae`, told what to check](s-vae-pytorch-auto-2/report.md) | `ce59db0` | Did not match | -142.29 | -108.43 ±1.084 | 1 | 363 s |
| [`dual-contrastive-learning`](dual-contrastive-learning-auto/report.md) | `ce59db0` | Not attempted | none | 95.93 ±0.959 | 0 | 53 s |
| [`dual-contrastive-learning`, told what to check](dual-contrastive-learning-auto-2/report.md) | `ce59db0` | Reproduced | 92.31 | 92.40 ±0.924 | 1 | 5135 s |
| [`tcn`, told what to check](tcn-auto-4/report.md) | `ce59db0` | Did not match | 2.97 | 3.07 ±0.031 | 1 | 3568 s |

- **The scout alone was right for none of the three.** Two suggestions were denied, and for `s-vae` it found nothing. Told once which number and command to check, it got all three
  through the harness's checks.
- **`graphmae`.** The suggested command left out `--use_cfg`, without which the script does not use the paper's settings, so it was denied. Then no attempt got past the install.
  The repo asks for `pyyaml==5.4.1`, which pip can no longer build. The agents tried four versions of Cython and then setuptools. None of that can help, because pip builds each
  package on its own. The error that they were shown did not name the package that failed. The harness names it now, and asks PyPI which versions come ready-made.
  But `graphmae` was not run again. It would probably not have got much further: it needs DGL for the GPU, and the site that pip got it from is gone.
- **`s-vae`.** The scout found nothing, because the code prints the result only as `LL`, for log-likelihood. Told what to check, the example ran, and gave a far worse number than the paper.
  This says something about the example, which trains for one epoch, and nothing about the paper, which trains until the result stops improving. Claude overlooked that. By the rule
  above, this claim should have been denied. The harness had doubted it once, because the command does not name the row of the table that the number is from. But only the scout got
  to see that. The question shows such a doubt now.
- **`dual-contrastive-learning`.** The first suggestion paired the average over five datasets with a command that trains on one, so it was denied. The README names no command for a single result.
  Claude gave one with the settings of the paper: 30 epochs, batches of 64, a learning rate of 2e-5. It ran at the first attempt, and
  both checks came close too, with 92.09 and 92.53. The authors' code tests after every epoch and prints the best of its 30 results. So that is the number compared here.
- **`tcn`.** This time all three runs trained to the end, for 17 to 19 minutes each. They gave a loss of 3.00, 2.98 and 2.96. A lower loss is better, so the authors' code now does better
  than their paper says. That is a miss all the same: the number in the paper is not the one that the code gives.

**Tests after these runs.** The harness was then changed because of what they had shown. To try the new version, it got a link to a paper that had not been run here, though Claude had
read its code: [GRACE](https://github.com/CRIPAC-DIG/GRACE), four times. The code was still changing between the tests, so these are no official runs, and there is no record of them here.

- The scout found a right number by itself every time that the user had asked, 83.2 or 83.3. Then `train.py` crashed, because it was written for an older PyTorch Geometric.
- **Twice in auto mode:** failed. The fix is an edit to `train.py`, and auto mode refuses it, because that script also does the scoring. The first edit that the agents suggested was
  wrong anyway, and the second was right. After the first failure, the lead opened the paper again by itself, which hid the verdict from the user. The harness does not allow that any more.
- **Twice in step mode:** in the first one, the agents asked twice for a version that was installed already, and suggested an edit that would have dropped a step of the data preparation.
  Claude said no. Since then, the harness shows the fixer what the installed function takes, and sends an edit back if it drops an argument. In the second one, the right edit came
  up for approval. Claude stopped there, because that decision belongs to a person.
- By hand, in the same container and with that one line changed, the code gave 83.5, 83.4, and offline 83.9 and 83.9.

### GRACE, run by the author

After those tests the author ran GRACE from a clean clone, with `Reproduce https://github.com/CRIPAC-DIG/GRACE in step mode.`, and answered the questions.

| Case | Commit | Verdict | Measured | Claimed | Attempts | Start to verdict |
| --- | --- | --- | --- | --- | --- | --- |
| [`grace`, step mode](grace-step/report.md) | `deaeb42` | Not attempted | none | 83.2 | 0 | 83 s |
| [`grace`, step mode, again](grace-step-2/report.md) | `dd954d6` | Reproduced, but [the wrong score was compared](grace-step-2/NOTE.md) | 82.9 | 83.2 ±1.0 | 2 | 1215 s, mostly waiting for an answer |

- **First run.** The scout quoted the right line of the paper, with the right command and label. But it wrote the number as 0.832, the way the code prints it, and not as 83.2. The harness
  answered that no line has that number, the scout sent the same eight times, and the case ended before any question. That is a fault of the harness. Since then, it takes such a number as
  the paper writes it, and if a number is not in the quoted line at all, it says which ones are.
- **Second run.** The code crashed as expected. The first edit that the fixer suggested would have dropped a step of the data preparation, and the harness sent it back. The second one was
  right, `transform=T.NormalizeFeatures()`, and the author allowed it. Both offline runs came close to the paper's number, but it was compared with the wrong score. The paper gives an accuracy,
  which this code prints as `F1Mi`. The scout chose `F1Ma`, and the author allowed that as well. With `F1Mi`, the same two runs give 84.08, which is within the allowed gap too.
- **What changed because of it.** The harness had kept only the first 110 characters of the table's caption, which end right before "of accuracy", so it did not warn. Now it reads the whole
  caption, and sends such a choice back with the label that fits. Replayed from the same moment, the scout then sent the right label in 25 of 25 tries.

## Prepared papers

22 December 2026. These five come with a claim file. Each run started with `Reproduce <name> in auto mode.` Then the author ran `resnet20` in step mode, once on the same day and once
on 23 December.

| Case | Commit | Verdict | Measured | Claimed | Attempts | Start to verdict |
| --- | --- | --- | --- | --- | --- | --- |
| [`sgc`](sgc-auto/report.md) | `c47ccc2` | Reproduced | 81.03 | 81.0 ±0.5 | 2 | 87 s |
| [`pygcn`](pygcn-auto/report.md) | `c47ccc2` | Did not match | 82.97 | 81.5 ±0.5 | 1 | 58 s |
| [`resnet20`](resnet20-auto/report.md) | `c47ccc2` | Failed | none | 91.73 ±0.1 | 1 | 61 s |
| [`resnet20`, step mode](resnet20-step/report.md) | `71e194d` | Failed | none | 91.73 ±0.1 | 2 | 349 s |
| [`resnet20`, step mode, second run](resnet20-step-2/report.md) | `deaeb42` | Reproduced | 91.73 | 91.73 ±0.1 | 2 | 262 s |
| [`slicegpt-6b7`](slicegpt-6b7-auto/report.md) | `c47ccc2` | Not attempted | none | 11.90 ±0.12 | 0 | under 1 s |
| [`whisper`](whisper-auto/report.md) | `c47ccc2` | Failed | none | 4.26 ±0.1 | 6 | 342 s |
| [`whisper`, second run](whisper-auto-2/report.md) | `af52112` | Reproduced | 4.28 | 4.26 ±0.1 | 4 | 1046 s |

- **`resnet20`** is meant to fail in auto mode: the paper's evaluation script needs an edit, and auto mode refuses such edits.
- **`resnet20`, step mode.** Here the author of this project answered every question, and not Claude. In the first run, the repaired code ran and printed 91.730, but the final check was
  answered with Deny. Without that check there is no verdict on the number, so the case counts as failed. In the second run the author approved an edit of the same kind, and the
  final check. The checkpoint does not say in which epoch it was saved, so the script now takes 0 instead of crashing. How it computes the accuracy did not change. Both offline
  runs gave 91.730.
- **`pygcn`** ran cleanly three times, with 83.4, 84.1 and 81.4. The mean is above the claim by more than the allowed gap, which counts as a miss.
- **`whisper`, first run,** was expected to be reproduced. The agents lost three attempts on installs that failed, then added
  what was missing one package at a time, and ran out of attempts with only FFmpeg left to add. Its report says that adding
  FFmpeg "was" the fix. That is wrong: nobody added it.
- **`whisper`, second run.** The three failed installs were the harness's fault: Python 3.9 and 3.10 come with an old pip that rejects a
  package PyTorch needs. After that was fixed, `whisper` was the only paper that was run again. This time the agents picked Python 3.11, which was
  never affected, so the better result is partly luck. Its report calls the number a "BLEU score". It is the word error rate.

## How to read this

- None of these papers is a random sample. The prepared ones were chosen to show different outcomes, and the harness and prompts were developed on them. The
  first four links were picked before their first run. `dgi` and `gcnii` had never been opened, for `tcn` the harness had once listed the commands, and `hgcn` had been
  used in development. The three papers picked by a rule are the only ones that the harness had never met, and three are too few for a success rate.
- Docker layers, datasets and models were mostly on the machine already. A first run takes longer. The second `whisper` run had to
  download PyTorch again after it added FFmpeg.
- "In short" at the end of each report was written by the local model and is published unedited. Everything above it comes from the harness.

## Files

- `report.md`: the verdict, the environment, every step, and any edit
- `run.json`: the frozen claim, the exact packages and the measured values
- `attempts.jsonl`: every event with its time

`repro publish <case>` writes these. It leaves out the GPU's serial number and never replaces a published case.
