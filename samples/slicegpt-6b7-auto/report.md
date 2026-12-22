# slicegpt-6b7: Not attempted

needs about 18000 MiB of GPU memory; NVIDIA GeForce RTX 4060 Laptop GPU has 7588 MiB usable; needs 40000 MB of system memory; this machine has 7791 MB.

| | |
| --- | --- |
| Paper | https://arxiv.org/abs/2401.15024 |
| Code | https://github.com/microsoft/TransformerCompression at `183cd92d8469` |
| Command | `cd experiments && python run_slicegpt.py --model facebook/opt-6.7b --sparsity 0.25 --cal-nsamples 1024 --seed {seed} --device cuda:0 --no-wandb` |
| Claimed | 11.90, allowed gap 0.12 |
| Attempts before the check | 0, 0 s |
| Mode | auto |

## In short

The reproduction could not run because the GPU memory requirement (about 18000 MiB) far exceeded the available memory on this machine (7588 MiB), and system memory was also insufficient. The code was not modified to work around these hardware limitations, so the paper's result remains unconfirmed or refuted.

*Written by a local model. Everything above this section comes from the harness.*
