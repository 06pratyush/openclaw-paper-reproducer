# How it works

There is a picture in the [README](../README.md#how-it-works). These are the steps behind it, and the rules that keep the verdict honest.

## Step by step

1. **Pre-flight.** Does it fit this GPU, memory and disk? If not, it stops before downloading anything.
2. **Scout** picks one result from the README or the paper, the command that gives it, and the words that the code prints before the number. The harness checks that all of these really stand there. **You confirm the choice**, in both modes. The [prepared papers](using.md#prepared-papers) skip this step, because their claims come with this repo.
3. **Reader** reads the repo and submits a Python version and a package list.
4. **Attempt.** The harness builds a container and runs the paper's command. For a paper from a link, it also sets a few variables: no Weights & Biases login, no windows for plots, no output held back, and files saved with an old PyTorch may be loaded.
5. **Fixer** reads the error and submits one fix. The harness adds what a small model cannot know: which versions of a package pip can still install, or what a function of the installed version takes now. Steps 4 and 5 repeat, up to 6 attempts. Installs that fail have a limit of 6 of their own.
6. **Final check.** The harness takes a clean copy of the repo, applies the approved edits, and runs the command again without network, 2 or 3 times. It compares the result with the claim and writes the verdict.
7. **Reporter** explains what happened. The numbers and the verdict come from the harness.

If the agents' model and an experiment do not fit on the GPU together, the model makes room, and comes back afterwards.

## What keeps the verdict honest

**The goal cannot move**

- The claim, command, way of reading the number and allowed gap are frozen and hashed before the first run.
- An agent can only suggest a claim. The number must stand in the README, the paper or your message, and only a person can confirm it.
- Better than claimed is still a miss.

**Agents can do very little**

- They get no shell. They can only submit package names, a few harmless settings and small text edits, and the harness judges each one.
- Only an edit that changes where a name is imported from passes by itself. Everything else needs you. Auto mode does not ask about edits, so it refuses the rest.
- An edit that contains the claimed number is refused.
- The paper's code runs in a container without root rights, and the final check has no network.

**Your answer counts for exactly what you saw**

- An approval covers one exact state of the case. Any change after it needs a new one.
- An edit that you refuse is not asked again, and the third refusal ends the case as failed.
- A question that nobody answers is never taken as a yes.

**The number is read in one fixed way**

- For the prepared papers, the number must appear exactly once in the output, and large downloads are checked against a SHA-256 that is part of the claim.
- For any other paper, the last number after the confirmed words counts.

**Nothing disappears**

- A verdict closes the case. Starting another paper early is recorded as abandoned, not deleted.
- When the lead tells you the result, the harness has drafted the words. If the verdict or the measured number is missing, the plugin sends the message back.

## What it does not protect you from

The harness makes sure that the number was measured honestly. It cannot know whether it is the right number to measure. That is why the [question before the first run](using.md#the-question-before-the-first-run) matters: two of our own runs compared the wrong thing, [S-VAE](../samples/README.md#papers-picked-by-a-rule) and [GRACE](../samples/README.md#grace-run-by-the-author), because the answer to it was a wrong yes.
