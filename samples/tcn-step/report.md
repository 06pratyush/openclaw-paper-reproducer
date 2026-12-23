# tcn: Failed

Abandoned: https://github.com/THUDM/GraphMAE was started before this case finished.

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
| Attempts before the check | 0, 0 s |
| Mode | step |
| Environment | Python 3.11: numpy scipy torch |

## Steps

1. Claim found: 3.07, in PAPER.txt line 297, under 'Table 5: An evaluation of gating in TCN. A plain TCN is comp', column 'TCN': Nottingham (loss) | 3.07 | 3.12 |
2. A person approved: Is this the right claim to check?
3. Environment chosen: Python 3.11 with numpy, scipy, torch
4. A person approved: Attempt 1: tcn
