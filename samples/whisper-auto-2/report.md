# whisper: Reproduced

measured 4.28, claimed 4.26, gap +0.02, allowed 0.1.

| | |
| --- | --- |
| Paper | https://arxiv.org/abs/2212.04356 |
| Code | https://github.com/openai/whisper at `86098128c0b4` |
| Command | `python repro_notebook.py` |
| Claimed | 4.26, allowed gap 0.1 |
| Measured | 4.28, gap +0.02 |
| Offline runs | 4.28, 4.28 |
| Attempts before the check | 4, 8 min |
| Mode | auto |
| Environment | Python 3.11: numba==0.68.1 numpy==2.4.6 torch==2.11.0+cu128 tqdm==4.70.2 more-itertools==11.2.1 tiktoken==0.14.0 jiwer==4.0.0 torchaudio==2.11.0+cu128 pandas==3.1.2 regex==2026.12.19 ipywidgets==8.1.9 torchcodec==1.0.0+cpu |
| System packages | ffmpeg |
| GPU | NVIDIA GeForce RTX 4060 Laptop GPU |

## Steps

1. Environment chosen: Python 3.11 with numba, numpy, torch, tqdm, more-itertools, tiktoken, jiwer, torchaudio, pandas, regex
2. Attempt 1 failed: ImportError: IProgress not found. Please update jupyter and ipywidgets. See https://ipywidgets.readthedocs.io/en/stable/user_install.html
3. Environment changed: added ipywidgets
4. Attempt 2 failed: ImportError: TorchCodec is required for load_with_torchcodec. Please install torchcodec to use this function.
5. Environment changed: added torchcodec
6. Attempt 3 failed: RuntimeError: Failed to create AudioDecoder for /cache/.cache/LibriSpeech/test-clean/1089/134686/1089-134686-0000.flac: Could not load libtorchcodec. Likely causes: 1. FFmpeg is not properly installed
7. Environment changed: added ffmpeg
8. Attempt 4 ran cleanly

## In short

The code failed due to missing dependencies: first IProgress, then TorchCodec, and finally FFmpeg/libtorchcodec. After installing ipywidgets, torchcodec, and ffmpeg, the reproduction ran cleanly. The verdict is reproduced: the measured BLEU score of 4.28 matches the claimed 4.26 within the allowed gap of 0.1, confirming the paper's result.

*Written by a local model. Everything above this section comes from the harness.*
