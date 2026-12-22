# pygcn: Did not match

measured 82.97, claimed 81.5, gap +1.47, allowed 0.5.

| | |
| --- | --- |
| Paper | https://arxiv.org/abs/1609.02907 |
| Code | https://github.com/tkipf/pygcn at `1600b5b748b3` |
| Command | `cd pygcn && PYTHONPATH=.. python train.py --seed {seed}` |
| Claimed | 81.5, allowed gap 0.5 |
| Measured | 82.97, gap +1.47 |
| Offline runs | 83.4000, 84.1000, 81.4000 |
| Attempts before the check | 1, 12 s |
| Mode | auto |
| Environment | Python 3.11: numpy==2.4.6 torch==2.11.0+cu128 scipy==1.17.1 |
| GPU | NVIDIA GeForce RTX 4060 Laptop GPU |

## Steps

1. Environment chosen: Python 3.11 with numpy, torch, scipy
2. Attempt 1 ran cleanly

## In short

The code ran cleanly but produced a result of 82.97, which differs from the paper's claimed value of 81.5 by more than the allowed gap of 0.5. No edits were applied since the code executed without errors. The verdict indicates a mismatch between the measured and claimed results.

*Written by a local model. Everything above this section comes from the harness.*
