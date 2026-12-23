# resnet20: Failed

a person said no at: Run the final check.

| | |
| --- | --- |
| Paper | https://arxiv.org/abs/1512.03385 |
| Code | https://github.com/akamaster/pytorch_resnet_cifar10 at `d5489e8995e8` |
| Command | `python -u trainer.py --arch=resnet20 --evaluate --resume=pretrained_models/resnet20-12fca82f.th` |
| Claimed | 91.73, allowed gap 0.1 |
| Attempts before the check | 2, 30 s |
| Mode | step |
| Environment | Python 3.11: torch torchvision |

## Edits to the paper's code

`trainer.py` (evaluation)

```diff
- args.start_epoch = checkpoint['epoch']
- best_prec1 = checkpoint['best_prec1']
+ args.start_epoch = checkpoint.get('epoch', 0)
+ best_prec1 = checkpoint.get('best_prec1', 0)
...
- print("=> loaded checkpoint '{}' (epoch {})"
-       .format(args.evaluate, checkpoint['epoch']))
+ print("=> loaded checkpoint '{}'".format(args.resume))
```

## Steps

1. Environment chosen: Python 3.11 with torch, torchvision
2. A person approved: Attempt 1: resnet20
3. Attempt 1 failed: KeyError: 'epoch'
4. Edit to trainer.py proposed: trainer.py runs the evaluation
5. Edit to trainer.py proposed: trainer.py runs the evaluation
6. Edit to trainer.py proposed: trainer.py runs the evaluation
7. A person approved: Edit the paper's code, then run it
8. Attempt 2 ran cleanly
9. A person refused: Run the final check

## In short

The code failed because a person refused to run the final check after the evaluation ran cleanly. The report cannot be finalized without that verification step.

*Written by a local model. Everything above this section comes from the harness.*
