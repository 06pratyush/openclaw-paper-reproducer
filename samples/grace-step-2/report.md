# grace: Reproduced

Measured 82.9, claimed 83.2. That is 0.3 lower, and up to 1.0 higher or lower is allowed.

| | |
| --- | --- |
| Paper | https://arxiv.org/abs/2006.04131 |
| Code | https://github.com/CRIPAC-DIG/GRACE at `b3b5ac3fcbaa` |
| Command | `python train.py --dataset Cora` |
| Claimed | 83.2, allowed gap 1.0, twice the authors' own ±0.5 |
| Claim found in | PAPER.txt line 170, under 'Table 5: The performance of model variants along with the or', column 'Cora': GRACE \| 83.2±0.5 \| 72.1±0.5 \| 86.7±0.1 \| 84.2±0.1 \| |
| Claim chosen by | an agent, then confirmed by a person |
| Command chosen by | the README |
| Read from the output | the last number after `F1Ma` |
| Measured | 82.9, 0.3 lower than claimed |
| Offline runs | 82.5100, 83.3000 |
| Attempts before the check | 2, 49 s |
| Mode | step |
| Environment | Python 3.11: torch==2.11.0+cu128 torch-geometric==2.8.1 scikit-learn==1.9.1 numpy==2.4.6 PyYAML==6.0.5 |
| GPU | NVIDIA GeForce RTX 4060 Laptop GPU |

## Edits to the paper's code

`train.py` (evaluation)

```diff
...
- T.NormalizeFeatures())
+ transform=T.NormalizeFeatures())
```

## Steps

1. Claim found: 83.2, in PAPER.txt line 170, under 'Table 5: The performance of model variants along with the or', column 'Cora': GRACE | 83.2±0.5 | 72.1±0.5 | 86.7±0.1 | 84.2±0.1 |
2. A person approved: Is this the right claim to check?
3. Environment chosen: Python 3.11 with torch, torch-geometric, scikit-learn, numpy, pyyaml
4. A person approved: Attempt 1: grace
5. Attempt 1 failed: AttributeError: 'NormalizeFeatures' object has no attribute 'lower'
6. Edit to train.py proposed: train.py runs the evaluation
7. A person approved: Edit the paper's code, then run it
8. Attempt 2 ran cleanly
9. A person approved: Run the final check

## In short

The code failed because NormalizeFeatures was missing a lower attribute. Changing the call from T.NormalizeFeatures() to transform=T.NormalizeFeatures() fixed it, allowing the evaluation to run. The verdict is reproduced: the measured score of 82.9 matches the claimed 83.2 within the allowed gap of ±1.0.

*Written by a local model. Everything above this section comes from the harness.*
