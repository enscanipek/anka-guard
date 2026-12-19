# ANKA Guard validation

## CPU and distributed checks

The 0.1.0.dev6 development suite passed 67 tests on Intel macOS with
Python 3.11.9, PyTorch 2.2.2, NumPy 1.26.4 and Transformers 4.46.3.
The run included two-process Gloo checks and local Qwen2 and GPT-2 models.

## Single-GPU check of the 0.1.0.dev6 wheel

The Kaggle run used one Tesla T4, CUDA 13.0, Python 3.13.16,
PyTorch 2.11.0+cu130 and Transformers 4.57.3. The TestPyPI wheel had
SHA-256 `410d7d3a7728c6174b436352ba6ccc3bdaaf1c2bf4e7cebf6aa56f133fada8cf`.

On a small Qwen2 configuration, a separate PyTorch calculation matched
the observed CE, forward KL sum, total loss, gradients and updated
parameters. Maximum absolute differences were zero in this run.
The hybrid batch had two human and two synthetic targets. Only the
synthetic positions contributed to KL. A human-only batch made no
teacher call. Reference mode rejected human targets. Restoring model,
optimizer and guard state in memory reproduced the next update within
the test tolerances.

The pretrained check used [Qwen2.5-0.5B](https://huggingface.co/Qwen/Qwen2.5-0.5B/tree/060db6499f32faf8b98477b0a26969ef7d8b9987)
in FP32. Each student started from identical weights and ran two AdamW
updates on the same eight greedy completions. All 494,032,768 student
parameters were trainable. Each update included 64 synthetic targets.

| Measurement | CE | ANKA-v3 |
| --- | ---: | ---: |
| Learning rate | 0.00002 | 0.00001 |
| CE at step 1 | 1.693499 | 1.693499 |
| Weighted KL at step 1 | 0 | 0 |
| Weighted KL at step 2 | 0 | 0.450406 |
| Teacher targets per update | 0 | 8 |
| Teacher calls per update | 0 | 1 |

The reference model's parameter digest remained unchanged. Both students
updated and their final digests differed. The reference model stayed in
memory for both arms. The run cannot estimate the incremental memory cost
of a teacher in an independent CE training job.

## Scope

These tests check software behavior. They cannot establish protection
against model collapse or generalization to new data. The GPU run used
the dev6 wheel. Any 0.1.0 wheel must be identified by its own digest.
The ten-generation Turkish Wiki-40B experiment has its own evaluation
protocol. The experimental hybrid mode was outside that study.
