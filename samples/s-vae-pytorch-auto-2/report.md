# s-vae-pytorch: Did not match

Measured -142.2904, claimed -108.43. That is 33.8604 lower, and up to 1.084 higher or lower is allowed.

| | |
| --- | --- |
| Paper | https://arxiv.org/abs/1804.00891 |
| Code | https://github.com/nicola-decao/s-vae-pytorch at `671c46c0772a` |
| Command | `python examples/mnist.py` |
| Claimed | -108.43, allowed gap 1.084 |
| Claim found in | PAPER.txt line 95, under 'Table 1: Summary of results (mean and standard-deviation ove', column '𝒮-VAE / LL': d=5 \| -110.21±.21 \| -112.98±.21 \| -100.16±.22 \| 12.82±.11 \| -108.43±.09 \| -111.19±.08 \| -97.84±.13 \| 13.35±.06 \| |
| Claim chosen by | an agent, then confirmed by a person |
| Command chosen by | an agent, because the README has no such line |
| Read from the output | the last number after `LL` |
| Measured | -142.2904, 33.8604 lower than claimed |
| Offline runs | -139.47248626514605, -145.10832719742112 |
| Attempts before the check | 1, 70 s |
| Mode | auto |
| Environment | Python 3.11: torch==2.11.0+cu128 numpy==2.4.6 scipy==1.17.1 torchvision==0.26.0+cu128 |
| GPU | NVIDIA GeForce RTX 4060 Laptop GPU |

## Steps

1. Claim found: -108.43, in PAPER.txt line 95, under 'Table 1: Summary of results (mean and standard-deviation ove', column '𝒮-VAE / LL': d=5 | -110.21±.21 | -112.98±.21 | -100.16±.22 | 12.82±.11 | -108.43±.09 | -111.19±.08 | -97.84±.13 | 13.35±.06 |
2. A person approved: Is this the right claim to check?
3. Environment chosen: Python 3.11 with torch, numpy, scipy, torchvision
4. Data that the code had saved in its own folder was kept for the next runs: data/
5. Attempt 1 ran cleanly

## In short

The code ran successfully but produced a result that differs from the paper's claimed value for d=5, exceeding the allowed gap of 1.084. The code itself was not modified to match the paper; the discrepancy appears to be inherent in the implementation or data differences.

*Written by a local model. Everything above this section comes from the harness.*
