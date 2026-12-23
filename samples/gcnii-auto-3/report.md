# gcnii: Reproduced

Measured 85.4, claimed 85.5. That is 0.1 lower, and up to 0.86 higher or lower is allowed.

| | |
| --- | --- |
| Paper | https://arxiv.org/abs/2007.02133 |
| Code | https://github.com/chennnM/GCNII at `ca91f5686c4c` |
| Command | `python -u train.py --data cora --layer 64 --test` |
| Claimed | 85.5, allowed gap 0.86 |
| Claim found in | README.md line 24, under 'Results', column 'Metric': \| Cora       \| 64 \| 85.5  \| Cham \| 8  \| 62.48 \| |
| Claim chosen by | an agent, then confirmed by a person |
| Command chosen by | an agent, because the README has no such line |
| Read from the output | the last number after `Test ... acc.:` |
| Measured | 85.4, 0.1 lower than claimed |
| Offline runs | 85.4, 85.4 |
| Attempts before the check | 1, 2 min |
| Mode | auto |
| Environment | Python 3.11: numpy==2.4.6 scipy==1.17.1 torch==2.11.0+cu128 networkx==3.6.1 scikit-learn==1.9.1 |
| GPU | NVIDIA GeForce RTX 4060 Laptop GPU |

## Steps

1. Claim found: 85.5, in README.md line 24, under 'Results', column 'Metric': | Cora       | 64 | 85.5  | Cham | 8  | 62.48 |
2. A person approved: Is this the right claim to check?
3. Environment chosen: Python 3.11 with numpy, scipy, torch, networkx, scikit-learn
4. Data that the code had saved in its own folder was kept for the next runs: pretrained/
5. Attempt 1 ran cleanly

## In short

The reproduction ran cleanly and confirmed the paper's result. The measured score of 85.4 is within the allowed gap of 0.86 of the claimed 85.5, so the claim holds. No code changes were needed.

*Written by a local model. Everything above this section comes from the harness.*
