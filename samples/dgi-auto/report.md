# dgi: Failed

the command ran without an error, but the output has no number after 'Average accuracy:'. Its last results: Loss: tensor(0.0441, device='cuda:0', / Average accuracy: tensor([0.8061], device='cuda:0').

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
| Attempts before the check | 2, 50 s |
| Mode | auto |
| Environment | Python 3.11: networkx numpy scipy torch |

## Edits to the paper's code

`utils/process.py` (import)

```diff
- from scipy.sparse.linalg.eigen.arpack import eigsh
+ from scipy.sparse.linalg import eigsh
```

## Steps

1. Claim found: 82.3, in PAPER.txt line 124, under 'Table 2: Summary of results in terms of classification accur', column 'Transductive / Cora': 𝐗,𝐀 | DGI (ours) | 82.3 ± 0.6% | 71.8 ± 0.7% | 76.8 ± 0.6% |
2. A person approved: Is this the right claim to check?
3. Environment chosen: Python 3.11 with networkx, numpy, scipy, torch
4. Attempt 1 failed: ModuleNotFoundError: No module named 'scipy.sparse.linalg.eigen.arpack'; 'scipy.sparse.linalg.eigen' is not a package
5. Edit to utils/process.py applied: only the module a name is imported from changed
6. Attempt 2 ran cleanly

## In short

The code failed to run because the output had no numerical value after 'Average accuracy:', only showing a tensor. The fix changed the import in utils/process.py from scipy.sparse.linalg.eigen.arpack to scipy.sparse.linalg, which allowed the script to run cleanly. Since no number was measured, the paper's claim of 82.3% is neither confirmed nor refuted.

*Written by a local model. Everything above this section comes from the harness.*
