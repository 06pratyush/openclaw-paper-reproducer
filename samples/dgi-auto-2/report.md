# dgi: Reproduced

Measured 81.79, claimed 82.3. That is 0.51 lower, and up to 1.2 higher or lower is allowed.

| | |
| --- | --- |
| Paper | https://arxiv.org/abs/1809.10341 |
| Code | https://github.com/PetarV-/DGI at `61baf67d7052` |
| Command | `python execute.py` |
| Claimed | 82.3, allowed gap 1.2, twice the authors' own ±0.6 |
| Claim found in | PAPER.txt line 124, under 'Table 2: Summary of results in terms of classification accur', column 'Transductive / Cora': 𝐗,𝐀 \| DGI (ours) \| 82.3 ± 0.6% \| 71.8 ± 0.7% \| 76.8 ± 0.6% \| |
| Claim chosen by | an agent, then confirmed by a person |
| Command chosen by | an agent, because the README has no such line |
| Read from the output | the last number after `Average accuracy:` |
| Measured | 81.79, 0.51 lower than claimed |
| Offline runs | 82.0400, 81.5400 |
| Attempts before the check | 2, 43 s |
| Mode | auto |
| Environment | Python 3.11: torch==2.11.0+cu128 numpy==2.4.6 scipy==1.17.1 networkx==3.6.1 |
| GPU | NVIDIA GeForce RTX 4060 Laptop GPU |

## Edits to the paper's code

`utils/process.py` (import)

```diff
- from scipy.sparse.linalg.eigen.arpack import eigsh
+ from scipy.sparse.linalg import eigsh
```

## Steps

1. Claim found: 82.3, in PAPER.txt line 124, under 'Table 2: Summary of results in terms of classification accur', column 'Transductive / Cora': 𝐗,𝐀 | DGI (ours) | 82.3 ± 0.6% | 71.8 ± 0.7% | 76.8 ± 0.6% |
2. A person approved: Is this the right claim to check?
3. Environment chosen: Python 3.11 with torch, numpy, scipy, networkx
4. Attempt 1 failed: ModuleNotFoundError: No module named 'scipy.sparse.linalg.eigen.arpack'; 'scipy.sparse.linalg.eigen' is not a package
5. Edit to utils/process.py applied: only the module a name is imported from changed
6. Attempt 2 ran cleanly

## In short

The code failed because it tried to import 'scipy.sparse.linalg.eigen.arpack' as a module, but that path doesn't exist. The fix was to change the import to use 'scipy.sparse.linalg' directly, which is the correct package structure. The verdict means the reproduction succeeded: running the code produced 81.79%, which matches the claimed 82.3% within the allowed gap of 1.2%.

*Written by a local model. Everything above this section comes from the harness.*
