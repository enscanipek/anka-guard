# ANKA Guard validation

## 0.1.1 in the Bilge R1 study

The [Bilge R1 application record](BILGE_R1.md) describes a separate training
run using the released wheel on two Tesla T4 GPUs. The wheel SHA-256 recorded
by the run matches the [PyPI release](https://pypi.org/project/anka-guard/0.1.1/#files).

```text
7ce6e6c2a051cdd574cf8b4f55322baf2e954625d3d34d53a636b1b7822abd7b
```

One process split the model across the devices. The loop used
`route_targets`, `causal_ce_sum`, `forward_kl_sum` and `anka_loss`
with PEFT and gradient scaling. These observations apply to the recorded
configuration. The run adds no unit tests and does not establish support
for `train_step` with PEFT, Hugging Face Trainer or multi-process NCCL.

## 0.1.1 on Intel macOS

All 78 source tests passed in 28.494 seconds. No tests were skipped.
Both distributed tests used two Gloo processes on the loopback interface
(`lo0`). The run used Python 3.11.9, PyTorch 2.2.2, NumPy 1.26.4,
Transformers 4.46.3 and Tokenizers 0.20.3. All six package modules
matched the Python files in the Tesla T4 candidate wheel byte for byte.

```sh
GLOO_SOCKET_IFNAME=lo0 ANKA_TEST_DDP=1 PYTHONPATH=src python -m unittest discover -s tests -v
```

## 0.1.1 candidate on one Tesla T4

**2026-12-20 · Kaggle · FP32 · `T4_CORE_OK` · `PASS` · 160.27 s**

The test installed a local candidate wheel embedded in the notebook.
The result applies to that exact wheel. Its SHA-256 was
`b8d5163d6233037fab84a1cf794573c062f31fb3e988f64ef6fae84cb41c777d`.
The result JSON had SHA-256
`fd5c839ad31ecd81c828128e1f8cdd97a8c7b2127336619f92508d16d0a33c07`.

### Padding regression

With a selected teacher, the input `[2, 9, 10]` tagged
`[pad, synthetic, synthetic]` produced CE labels `[-100, -100, 10]`
and KL mask `[false, false, true]`. Only token 10 was a target.
The empty update was rejected without advancing the guard counter.
The absolute CE and KL differences from a direct calculation for
this case were both zero. The small Qwen2 resume check also gave
a maximum absolute parameter difference of zero.

### Comparison with 0.1.0

Both runs used the same pinned Qwen2.5-0.5B revision, eight Turkish
prompts and 64 synthetic targets per update. Each arm ran two FP32
AdamW steps on the same batch. All recorded loss components, teacher
selections and final parameter digests matched across versions within
each arm. The teacher stayed fixed. These checks cover a prompted
batch and a separate padding regression. They do not measure the
effect on recursive training or relative training speed.

## PyPI 0.1.0 on one Tesla T4

**2026-12-20 · Kaggle · `T4_CORE_OK` · `PASS_WITH_WARNING`**

Both the numerical check and the pretrained model check passed. A separate
diagnostic reproduced a target masking issue for left-padded sequences
without a prompt. The pretrained check used a prompt for every sequence.

### Release and environment

- [PyPI 0.1.0](https://pypi.org/project/anka-guard/0.1.0/) · `anka_guard-0.1.0-py3-none-any.whl`
- Wheel SHA-256 · `e3037bb29df45dbd3b27ab2772203afaae24b190d6de3be2df03668d739cff05`
- Tesla T4 with 14,912 MiB · CUDA 13.0 · Python 3.13.16 · PyTorch 2.11.0+cu130
- Transformers 4.57.3 · Tokenizers 0.22.1 · Hugging Face Hub 0.36.0 · Safetensors 0.6.2 · NumPy 2.1.3
- FP32 · eager attention · seed 2204

The notebook verified the wheel digest before installation and compared the
installed package sources with the wheel. The two script digests in the
result file match the scripts assembled from the notebook cells.

### Numerical check on a small Qwen2 model

An independently implemented PyTorch calculation used the same examples and
starting weights as the package calculation. The teacher and student started
with different weights to exercise nonzero forward KL on the first update.

| Quantity | Maximum absolute difference |
| --- | ---: |
| Cross-entropy (CE) | 3.5561e-7 |
| Forward KL sum | 0 |
| Weighted KL | 0 |
| Total loss | 3.1292e-7 |
| Gradients | 5.9605e-8 |
| Updated parameters | 7.4506e-9 |
| Parameters after the second update, resumed vs. uninterrupted | 0 |

The selected microbatch contained 5 of 59 valid targets. The inclusion
probability was 1/8 per microbatch. Variable continuation lengths explain
why the observed token coverage differed from 1/8. The check used absolute
tolerance 2e-6 and relative tolerance 1e-5 for gradients and parameters.
The in-memory resume test restored the student, AdamW state and guard
counter with the same teacher and data. Dropout was disabled.

In hybrid mode, only the two synthetic targets in a mixed batch of four
targets contributed to KL. A human-only batch made no teacher call.
Reference mode rejected human targets.

### Pretrained Qwen2.5-0.5B

The [pinned base model](https://huggingface.co/Qwen/Qwen2.5-0.5B/tree/060db6499f32faf8b98477b0a26969ef7d8b9987)
generated eight greedy continuations of eight tokens each from Turkish
prompts. Both arms reused the same 64 synthetic targets in both updates.
Each student started from the same weights as the frozen teacher. All
494,032,768 student parameters were trainable. AdamW used weight decay
0.01 and learning rates of 2e-5 for CE and 1e-5 for ANKA.

| Arm | Update | CE | Weighted KL | Total loss | Teacher calls | Covered targets |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| CE | 1 | 1.525563 | 0 | 1.525563 | 0 | 0/64 |
| CE | 2 | 0.505876 | 0 | 0.505876 | 0 | 0/64 |
| ANKA | 1 | 1.525563 | 0 | 1.525563 | 1 | 8/64 |
| ANKA | 2 | 0.472117 | 0.213208 | 0.685325 | 1 | 8/64 |

ANKA selected zero-based slots 4 and 0. At update 2, the weighted KL
contribution was `(0.25 / 0.125) × 6.822666645 / 64 = 0.213208333`.
The teacher digest stayed unchanged. Both students changed and ended with
different parameter digests. The checks found finite gradients and parameters.

**Interpretation.** Losses were measured before each optimizer step.
The first update began with matching distributions and zero KL. The
learning rates already differed at that step. The second CE values were
measured before the first nonzero KL term affected the weights. Their
difference cannot establish a benefit from KL. The run used no held-out
evaluation or recursive generations.

Peak allocated GPU memory was 11,023.40 MiB for CE and 11,023.01 MiB for
ANKA. The teacher remained in memory for both arms. These measurements
cannot isolate the teacher's incremental memory cost. Total notebook time
was 171.86 seconds, including setup. Four updates do not support a
throughput comparison.

### Known limitation in 0.1.0

For a prompt-free sequence with sources `[synthetic, synthetic]`, the
router returned labels `[-100, 10]` for tokens `[9, 10]`. Prepending a
padding token produced `[-100, 9, 10]`. Token 9 then became a target
despite having no preceding context token. The expected labels under
padding invariance are `[-100, -100, 10]`. Use unpadded inputs or right
padding for prompt-free examples in 0.1.0.

### Reproduction record

Run `ANKA_Guard_0_1_0_Kaggle_T4.ipynb` in a fresh Kaggle notebook with
internet access and a Tesla T4. It uses one GPU and writes
`anka_guard_010_t4.json`. The JSON records the prompts, generated token
IDs, per-update measurements and model digests. Compare numerical checks
and the warning separately. Timing and output file hashes vary across runs.

| Archived artifact | SHA-256 |
| --- | --- |
| Notebook | `cd096f7156b0193d1ffa020100e1cef3c3d5127c2ae98fc7ba711ecdcb1adfe7` |
| Kaggle result JSON | `377f74fed7fe61ad80fc2ac4004c822c3d3851d67855b949a57ada230e993021` |

## Earlier development checks

### CPU and distributed checks

The 0.1.0.dev6 development suite passed 67 tests on Intel macOS with
Python 3.11.9, PyTorch 2.2.2, NumPy 1.26.4 and Transformers 4.46.3.
The run included two-process Gloo checks and local Qwen2 and GPT-2 models.

### Single-GPU check of the 0.1.0.dev6 wheel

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

The two GPU runs used separate release artifacts. Prompt equivalence
was not established, so the loss values cannot measure a version effect. The checks cover
software behavior. They do not establish protection against model collapse
or generalization to new data. The ten-generation Turkish Wiki-40B study
has its own evaluation protocol. The experimental hybrid mode was outside
that study. The 0.1.0 GPU run did not exercise Bilge, LoRA, mixed precision
or multi-GPU training.
