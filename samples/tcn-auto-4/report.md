# tcn: Did not match

Measured 2.9701, claimed 3.07. That is 0.0999 lower, and up to 0.031 higher or lower is allowed.

| | |
| --- | --- |
| Paper | https://arxiv.org/abs/1803.01271 |
| Code | https://github.com/locuslab/TCN at `2f8c2b817050` |
| Command | `cd TCN/poly_music && python music_test.py` |
| Claimed | 3.07, allowed gap 0.031 |
| Claim found in | PAPER.txt line 297, under 'Table 5: An evaluation of gating in TCN. A plain TCN is comp', column 'TCN': Nottingham (loss) \| 3.07 \| 3.12 \| |
| Claim chosen by | an agent, then confirmed by a person |
| Command chosen by | an agent, because the README has no such line |
| Read from the output | the last number after `loss:` |
| Measured | 2.9701, 0.0999 lower than claimed |
| Offline runs | 2.97527, 2.96496 |
| Attempts before the check | 1, 17 min |
| Mode | auto |
| Environment | Python 3.11: numpy==2.4.6 scipy==1.17.1 torch==2.11.0+cu128 |
| GPU | NVIDIA GeForce RTX 4060 Laptop GPU |

## Steps

1. Claim found: 3.07, in PAPER.txt line 297, under 'Table 5: An evaluation of gating in TCN. A plain TCN is comp', column 'TCN': Nottingham (loss) | 3.07 | 3.12 |
2. A person approved: Is this the right claim to check?
3. Environment chosen: Python 3.11 with numpy, scipy, torch
4. Attempt 1 ran cleanly

## In short

The code ran successfully but produced a loss of 2.9701, which is lower than the paper's claimed value of 3.07 for the plain TCN on Nottingham data. This difference exceeds the allowed gap of 0.031, indicating the reproduction did not match the claim. The code itself was not modified during this attempt.

*Written by a local model. Everything above this section comes from the harness.*
