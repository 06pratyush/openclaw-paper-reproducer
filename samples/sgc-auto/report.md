# sgc: Reproduced

measured 81.03, claimed 81.0, gap +0.03, allowed 0.5.

| | |
| --- | --- |
| Paper | https://arxiv.org/abs/1902.07153 |
| Code | https://github.com/Tiiiger/SGC at `2c7a2727e82e` |
| Command | `python citation.py --dataset cora --tuned --seed {seed}` |
| Claimed | 81.0, allowed gap 0.5 |
| Measured | 81.03, gap +0.03 |
| Offline runs | 81.0000, 81.1000, 81.0000 |
| Attempts before the check | 2, 25 s |
| Mode | auto |
| Environment | Python 3.11: numpy==2.4.6 scipy==1.17.1 networkx==3.6.1 scikit-learn==1.9.1 hyperopt==0.1.1 torch==2.11.0+cu128 |
| GPU | NVIDIA GeForce RTX 4060 Laptop GPU |

## Steps

1. Environment chosen: Python 3.11 with numpy, scipy, networkx==1.11, scikit-learn, hyperopt==0.1.1, torch
2. Attempt 1 failed. The packages could not be installed: ERROR: Cannot install hyperopt==0.1.1, networkx==1.11 and torch==2.11.0+cu128 because these package versions have conflicting dependencies.
3. Environment changed: networkx==1.11 to networkx>=2.5.1
4. Attempt 2 ran cleanly

## In short

The code failed to run due to conflicting dependencies when installing hyperopt, networkx, and torch. Changing networkx from version 1.11 to >=2.5.1 resolved the conflict. The reproduction succeeded with a measured score of 81.03, which matches the claimed result of 81.0 within the allowed gap of 0.5, confirming the paper's finding.

*Written by a local model. Everything above this section comes from the harness.*
