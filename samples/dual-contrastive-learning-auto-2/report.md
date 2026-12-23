# dual-contrastive-learning: Reproduced

Measured 92.31, claimed 92.40. That is 0.09 lower, and up to 0.924 higher or lower is allowed.

| | |
| --- | --- |
| Paper | https://arxiv.org/abs/2201.08702 |
| Code | https://github.com/hiyouga/Dual-Contrastive-Learning at `19cb149090f5` |
| Command | `python main.py --method dualcl --dataset sst2 --model_name bert --num_epoch 30 --train_batch_size 64 --lr 2e-5` |
| Claimed | 92.40, allowed gap 0.924 |
| Claim found in | PAPER.txt line 55, under 'Table 2: Accuracy on the test set. The models are trained wi', column 'SST-2': BERT \| DualCL \| 92.40±0.17 \| 97.20±0.17 \| 98.22±0.17 \| 95.56±0.14 \| 93.78±0.17 \| 95.43±0.16 \| |
| Claim chosen by | an agent, then confirmed by a person |
| Command chosen by | an agent, because the README has no such line |
| Read from the output | the last number after `best acc:` |
| Measured | 92.31, 0.09 lower than claimed |
| Offline runs | 92.09, 92.53 |
| Attempts before the check | 1, 27 min |
| Mode | auto |
| Environment | Python 3.11: numpy==1.23.5 torch==2.11.0+cu128 transformers==5.27.1 tqdm==4.70.2 |
| GPU | NVIDIA GeForce RTX 4060 Laptop GPU |

## Steps

1. Claim found: 92.40, in PAPER.txt line 55, under 'Table 2: Accuracy on the test set. The models are trained wi', column 'SST-2': BERT | DualCL | 92.40±0.17 | 97.20±0.17 | 98.22±0.17 | 95.56±0.14 | 93.78±0.17 | 95.43±0.16 |
2. A person approved: Is this the right claim to check?
3. Environment chosen: Python 3.11 with numpy<1.24, torch, transformers, tqdm
4. Attempt 1 ran cleanly

## In short

The reproduction ran successfully and confirmed the paper's result. The measured accuracy of 92.31% on SST-2 was within the allowed gap of 0.924 percentage points from the claimed value of 92.40%, meaning the code reproduces the paper's finding as expected.

*Written by a local model. Everything above this section comes from the harness.*
