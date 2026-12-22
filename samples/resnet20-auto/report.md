# resnet20: Failed

needs an edit that auto mode refuses: trainer.py runs the evaluation.

| | |
| --- | --- |
| Paper | https://arxiv.org/abs/1512.03385 |
| Code | https://github.com/akamaster/pytorch_resnet_cifar10 at `d5489e8995e8` |
| Command | `python -u trainer.py --arch=resnet20 --evaluate --resume=pretrained_models/resnet20-12fca82f.th` |
| Claimed | 91.73, allowed gap 0.1 |
| Attempts before the check | 1, 7 s |
| Mode | auto |
| Environment | Python 3.11: torch torchvision |

## Edit that was refused

`trainer.py` (evaluation)

```diff
...
- args.start_epoch = checkpoint['epoch']
- best_prec1 = checkpoint['best_prec1']
+ if 'epoch' in checkpoint:
+     args.start_epoch = checkpoint['epoch']
+ else:
+     args.start_epoch = 0
+ best_prec1 = checkpoint.get('best_prec1', 0.0)
...
- print("=> loaded checkpoint '{}' (epoch {})"
-       .format(args.evaluate, checkpoint['epoch']))
+ print("=> loaded checkpoint '{}'".format(args.resume))
...
```

## Steps

1. Environment chosen: Python 3.11 with torch, torchvision
2. Attempt 1 failed: KeyError: 'epoch'
3. Edit to trainer.py proposed but not applied, because auto mode refuses such edits: trainer.py runs the evaluation

## In short

The code failed with a KeyError: 'epoch' because the evaluation script tried to access an epoch field that wasn't present in the checkpoint. An edit to trainer.py was proposed but refused by auto mode, since it runs the evaluation and cannot be modified. Without this fix, no accuracy number was measured, so the paper's result of 91.73% remains neither confirmed nor refuted.

*Written by a local model. Everything above this section comes from the harness.*
