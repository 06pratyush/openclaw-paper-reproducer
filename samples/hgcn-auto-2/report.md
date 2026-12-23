# hgcn: Reproduced

Measured 93.985, claimed 93.79. That is 0.195 higher, and up to 0.938 higher or lower is allowed.

| | |
| --- | --- |
| Paper | https://github.com/HazyResearch/hgcn |
| Code | https://github.com/HazyResearch/hgcn at `a526385744da` |
| Command | `python train.py --task lp --dataset cora --model HGCN --lr 0.01 --dim 16 --num-layers 2 --act relu --bias 1 --dropout 0.5 --weight-decay 0.001 --manifold PoincareBall --log-freq 5 --cuda 0 --c None` |
| Claimed | 93.79, allowed gap 0.938 |
| Claim found in | README.md line 160, under 'Link prediction': Cora (Test ROC-AUC=93.79): |
| Claim chosen by | an agent, then confirmed by a person |
| Command chosen by | the README |
| Read from the output | the last number after `test_roc:` |
| Measured | 93.985, 0.195 higher than claimed |
| Offline runs | 93.9900, 93.9800 |
| Attempts before the check | 2, 55 s |
| Mode | auto |
| Environment | Python 3.11: numpy==1.23.5 scikit-learn==1.7.2 torch==2.11.0+cu128 torchvision==0.26.0+cu128 networkx==2.8.8 scipy==1.15.3 |
| Environment variables | DATAPATH=/work/data |
| GPU | NVIDIA GeForce RTX 4060 Laptop GPU |

## Steps

1. Claim found: 93.79, in README.md line 160, under 'Link prediction': Cora (Test ROC-AUC=93.79):
2. A person approved: Is this the right claim to check?
3. Environment chosen: Python 3.11 with numpy<1.24, scikit-learn, torch, torchvision, networkx<3, scipy
4. Attempt 1 failed: KeyError: 'DATAPATH'
5. Environment changed: DATAPATH=/work/data
6. Attempt 2 ran cleanly

## In short

The reproduction ran successfully. The code measured a Test ROC-AUC of 93.985 on the Cora dataset, which is within the allowed gap of ±0.938 from the claimed value of 93.79 found in README.md line 160. This confirms the paper's result.

*Written by a local model. Everything above this section comes from the harness.*
