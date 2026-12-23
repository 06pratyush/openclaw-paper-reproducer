# graphmae: Failed

No clean run after 6 attempts and 0 minutes.

| | |
| --- | --- |
| Paper | https://github.com/THUDM/GraphMAE |
| Code | https://github.com/THUDM/GraphMAE at `b14f080c9192` |
| Command | `python main_transductive.py --dataset cora --encoder gat --decoder gat --seed 0 --device 0 --use_cfg` |
| Claimed | 84.2, allowed gap 0.84 |
| Claim found in | README.md line 100, under 'Or you could run the code manually:', column 'Cora': \| GraphMAE(ours) \| 84.2±0.4 \| 73.4±0.4 \| 81.1±0.4 \| 71.75±0.17 \| 74.50±0.29 \| 96.01±0.08 \| |
| Claim chosen by | an agent, then confirmed by a person |
| Command chosen by | an agent, because the README has no such line |
| Read from the output | the last number after `final_acc:` |
| Attempts before the check | 6, 51 s |
| Mode | auto |
| Environment | Python 3.10: numpy torch dgl>=0.7.2 pyyaml==5.4.1 tqdm tensorboardX scikit-learn ogb cython>=3.0 setuptools>=64 |

## Steps

1. Claim found: 84.2, in README.md line 100, under 'Or you could run the code manually:', column 'Cora': | GraphMAE(ours) | 84.2±0.4 | 73.4±0.4 | 81.1±0.4 | 71.75±0.17 | 74.50±0.29 | 96.01±0.08 |
2. A person approved: Is this the right claim to check?
3. Environment chosen: Python 3.11 with numpy, torch, dgl>=0.7.2, pyyaml==5.4.1, tqdm, tensorboardX, scikit-learn, ogb
4. Attempt 1 failed. The packages could not be installed: AttributeError: 'build_ext' object has no attribute 'cython_sources' [end of output] note: This error originates from a subprocess, and is likely not a problem with pip.
5. Environment changed: added cython==0.29.34
6. Attempt 2 failed. The packages could not be installed: AttributeError: 'build_ext' object has no attribute 'cython_sources' [end of output] note: This error originates from a subprocess, and is likely not a problem with pip.
7. Environment changed: cython==0.29.34 to cython>=3.0
8. Attempt 3 failed. The packages could not be installed: AttributeError: 'build_ext' object has no attribute 'cython_sources' [end of output] note: This error originates from a subprocess, and is likely not a problem with pip.
9. Environment changed: Python 3.11 to 3.10, cython>=3.0 to cython==0.29.34
10. Attempt 4 failed. The packages could not be installed: AttributeError: 'build_ext' object has no attribute 'cython_sources' [end of output] note: This error originates from a subprocess, and is likely not a problem with pip.
11. Environment changed: cython==0.29.34 to cython>=3.0
12. Attempt 5 failed. The packages could not be installed: AttributeError: 'build_ext' object has no attribute 'cython_sources' [end of output] note: This error originates from a subprocess, and is likely not a problem with pip.
13. Environment changed: added setuptools>=64
14. Attempt 6 failed. The packages could not be installed: AttributeError: 'build_ext' object has no attribute 'cython_sources' [end of output] note: This error originates from a subprocess, and is likely not a problem with pip.

## In short

The code failed to run because installing the required packages kept failing with an AttributeError about cython_sources. After six attempts with different Python versions and Cython versions, no clean run was achieved, so the paper's result could not be confirmed or refuted.

*Written by a local model. Everything above this section comes from the harness.*
