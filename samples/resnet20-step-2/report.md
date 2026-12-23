# resnet20: Reproduced

Measured 91.73, claimed 91.73. That is the same, and up to 0.1 higher or lower is allowed.

| | |
| --- | --- |
| Paper | https://arxiv.org/abs/1512.03385 |
| Code | https://github.com/akamaster/pytorch_resnet_cifar10 at `d5489e8995e8` |
| Command | `python -u trainer.py --arch=resnet20 --evaluate --resume=pretrained_models/resnet20-12fca82f.th` |
| Claimed | 91.73, allowed gap 0.1 |
| Measured | 91.73, the same as claimed |
| Offline runs | 91.730, 91.730 |
| Attempts before the check | 2, 50 s |
| Mode | step |
| Environment | Python 3.11: torch==2.11.0+cu128 torchvision==0.26.0+cu128 |
| GPU | NVIDIA GeForce RTX 4060 Laptop GPU |

## Edits to the paper's code

`trainer.py` (evaluation)

```diff
- args.start_epoch = checkpoint['epoch']
- best_prec1 = checkpoint['best_prec1']
+ args.start_epoch = checkpoint.get('epoch', 0)
+ best_prec1 = checkpoint.get('best_prec1', 0)
...
-       .format(args.evaluate, checkpoint['epoch']))
+       .format(args.resume, args.start_epoch))
```

## Steps

1. Environment chosen: Python 3.11 with torch, torchvision
2. A person approved: Attempt 1: resnet20
3. Attempt 1 failed: KeyError: 'epoch'
4. Edit to trainer.py proposed: trainer.py runs the evaluation
5. A person approved: Edit the paper's code, then run it
6. Attempt 2 ran cleanly
7. A person approved: Run the final check

## In short

The code failed with a KeyError for 'epoch' because the checkpoint file didn't contain that key. I edited trainer.py to use .get() with default values instead of direct dictionary access, and updated the log message to reference args.resume instead of args.evaluate. The run completed successfully and produced 91.73% accuracy, which confirms the paper's result within the allowed gap of 0.1.

*Written by a local model. Everything above this section comes from the harness.*
