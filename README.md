# ANKA Guard

**0.1.1 · Alpha · Python 3.10+ · Apache-2.0**

Enes K. Canipek (ANKA Research Team)

What happens when each generation of a language model trains on text produced
by the previous one? ANKA Guard helps researchers compare standard
cross-entropy training with a fixed-teacher approach to limiting model collapse.

ANKA stands for *Adaptif Nesil Koruma Algoritması*. In the reference setup,
every student starts from the same model trained on human text (M0). The
previous generation supplies synthetic continuations. The student learns from
every valid continuation token through cross-entropy. On selected microbatches,
forward KL also compares the teacher's and student's next-token distributions
at the same positions. Human-written prompts provide context. The reference
setup adds no new human-written targets and replays no earlier human targets.

You provide the models, optimizer, tagged examples and training loop.
Each call to `train_step` performs one optimizer update. You control text
generation, student initialization and evaluation across generations.

## Installation

Python 3.10 or later is required. The base package provides configuration
and target routing. Use the `torch` extra for training or the `hf` extra
for the Qwen2 example. Choose the command for your environment.

| Use | Install from PyPI |
| --- | --- |
| Configuration and target routing | `python -m pip install "anka-guard==0.1.1"` |
| PyTorch training | `python -m pip install "anka-guard[torch]==0.1.1"` |
| PyTorch and Transformers | `python -m pip install "anka-guard[hf]==0.1.1"` |

To run the example from a source checkout, use `python -m pip install ".[hf]"`
in a fresh environment. For CUDA, install a compatible PyTorch build first.

## Quick start with a small Qwen2 model

This CPU example uses the `hf` extra and random weights. It requires no
downloaded checkpoint or tokenizer. The eight microbatches form one optimizer
update. With the preset, exactly one of the eight is selected for the teacher.

~~~python
from copy import deepcopy

import torch
from transformers import Qwen2Config, Qwen2ForCausalLM
from anka_guard import AnkaGuard, TrainingExample

torch.manual_seed(2204)
config = Qwen2Config(
    vocab_size=128, hidden_size=64, intermediate_size=128,
    num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
    max_position_embeddings=128, attention_dropout=0.0,
    bos_token_id=1, eos_token_id=2, pad_token_id=2, use_cache=False,
)
student = Qwen2ForCausalLM(config)
teacher = deepcopy(student).eval().requires_grad_(False)
guard = AnkaGuard.from_preset("anka-v3", teacher=teacher, pad_token_id=2)
optimizer = torch.optim.AdamW(student.parameters(), lr=guard.adjusted_lr(2e-5))
microbatches = [
    [TrainingExample([1, 3 + i, 2], ["prompt", "synthetic", "synthetic"])]
    for i in range(8)
]

for _ in range(2):
    result = guard.train_step(
        student=student, optimizer=optimizer, microbatches=microbatches
    )
    print(result.loss, result.ce_loss, result.weighted_kl_loss, result.teacher_calls)
~~~

The initial KL should be near zero because the teacher and student start
with identical weights. The example performs two updates of a single student.
The research setup used two workers and larger batches.

## Model and batch requirements

Both models accept `(input_ids, attention_mask)` and return a logits tensor
or an output with a tensor `.logits` of shape `[batch, time, vocabulary]`
with the same vocabulary order. ANKA Guard
supplies a boolean attention mask and applies the one-position causal shift
inside the loss. The optimizer must own only student parameters and support
`step()` without a closure. Its configured learning rate is used as supplied.

`batch` contains the examples for one microbatch. For gradient accumulation,
pass `microbatches=[[example_a], [example_b, example_c]]` instead. Either call
represents one update group and one optimizer step. The optional `microsteps`
argument sets the number of scheduled slots per rank for `microbatches`.
Retain empty interior slots as `[]`. Omitted trailing slots up to that count
are empty. Set `pad_token_id` to a valid token in your vocabulary. A teacher is
required on a rank only when the selected local slots contain synthetic targets.

Run the local CPU example from the source tree with PyTorch installed.

~~~sh
PYTHONPATH=src python examples/quickstart.py
~~~

## Research Preset

~~~python
summary = guard.configuration_summary(world_size=1, microsteps=8, micro_batch_size=1)
print(summary["recommended_protected_peak_lr"], summary["differences"])
~~~

The historical preset uses reference mode, KL weight `0.25`, temperature
`1.0`, teacher inclusion probability `1/8`, and seed `2204`. The reported
setup had two ranks, four microsteps per rank, and two examples per rank
per microstep. The baseline peak learning rate was `2e-5` and the protected
peak learning rate was `1e-5`, with `lr_multiplier=0.5`. The summary reports
the recommended peak. The actual rate comes from the optimizer's parameter
groups and any scheduler the caller runs.

The summary compares the runtime dimensions you supply with the historical
settings. Normalization uses the actual number of gradient-averaging ranks.
With `DistributedDataParallel`, all ranks must use the same guard configuration,
next group ID, and microstep schedule. Each rank supplies its own local data.
For `microbatches`, pass `microsteps` explicitly in general DDP use. The preset
defaults to four local slots on DDP. Global slots are ordered by microstep
and then by rank. Empty DDP slots use targetless student forwards to keep the
backward schedule aligned.

The lower-level `anka_guard.training.train_step` and `AnkaV3` remain available
for direct use. The low-level historical path accepts `historical_group_id`
and enforces the original two-rank layout.

## Learning Rate

`adjusted_lr(base_lr)` returns `base_lr * lr_multiplier` without changing
the guard, optimizer, or scheduler. Pass an unadjusted base rate when setting
up the optimizer. `train_step` uses the current rates in the optimizer's
parameter groups. In hybrid training, the multiplier applies to the optimizer
update shared by human and synthetic targets.

To set a custom multiplier, use the following configuration.

~~~python
guard = AnkaGuard(
    teacher=teacher, kl_weight=0.25, teacher_sampling=0.125,
    lr_multiplier=0.75, mode="hybrid", pad_token_id=2,
)
optimizer = torch.optim.AdamW(student.parameters(), lr=guard.adjusted_lr(2e-5))
~~~

For a standard CE baseline, keep the original learning rate.

~~~python
guard = AnkaGuard(teacher_sampling=0.0, lr_multiplier=1.0, pad_token_id=2)
optimizer = torch.optim.AdamW(student.parameters(), lr=guard.adjusted_lr(2e-5))
~~~

Setting `teacher_sampling=0` or `kl_weight=0` disables KL and leaves the
configured LR multiplier in effect. The default multiplier is `0.5`.

## Hybrid Training

Reference mode accepts prompt context and synthetic targets. It rejects valid
human training targets. Set `mode="hybrid"` to enable experimental mixed-source
routing. Human targets receive CE. Synthetic targets receive CE and, when
their microbatch is selected, forward KL. Callers supply the data mixture.

Use the source tags `prompt`, `human`, `synthetic`, and `pad`. Prompts stay in
the model context and are excluded from target losses. Preserve the first EOS
as a target by tagging it with the continuation source, even when EOS and
padding share a token ID. See `examples/hybrid_training.py` in the source tree
for a CPU example.

A target needs a non-padding token immediately before it. For a left-padded
sequence without a prompt, the first real token supplies context only. A
prompt or BOS tagged as `prompt` can predict the first continuation token.
Use source tags to distinguish padding from EOS. These rules cover target
masks. Model-specific position handling can still affect logits.

## Hugging Face Transformers Integration

The `hf` extra declares PyTorch >=2.2 and Transformers >=4.46.3,<5.
Transformers 5.x is outside the declared range for this release.
The Intel macOS CPU tests used Python 3.11.9, PyTorch 2.2.2, NumPy 1.26.4,
Transformers 4.46.3, and Tokenizers 0.20.3. These are the validated local
versions. The extra leaves dependency resolution open within its declared range.

~~~sh
HF_HUB_OFFLINE=1 PYTHONPATH=src python examples/transformers_quickstart.py
HF_HUB_OFFLINE=1 PYTHONPATH=src python examples/transformers_hybrid.py
~~~

The local examples initialize tiny Qwen2 models. The following integration snippet
assumes you have already prepared `microbatches` for your own model.
For a pretrained checkpoint
you already have on disk, load separate student and teacher instances. Prepare
the training microbatches with the checkpoint's tokenizer and explicit source
tags before calling the guard.

~~~python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from anka_guard import AnkaGuard

checkpoint_dir = "/path/to/local/causal-lm"
tokenizer = AutoTokenizer.from_pretrained(checkpoint_dir, local_files_only=True)
student = AutoModelForCausalLM.from_pretrained(
    checkpoint_dir, local_files_only=True, use_safetensors=True,
)
teacher = AutoModelForCausalLM.from_pretrained(
    checkpoint_dir, local_files_only=True, use_safetensors=True,
)
pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
guard = AnkaGuard.from_preset("anka-v3", teacher=teacher, pad_token_id=pad_id)
optimizer = torch.optim.AdamW(student.parameters(), lr=guard.adjusted_lr(2e-5))
result = guard.train_step(student=student, optimizer=optimizer, microbatches=microbatches)
~~~

Use a valid padding ID if the tokenizer has neither a padding nor an EOS ID.
Preserve an EOS target's source tag when its ID is also used for padding.
The training step sends token IDs and the attention mask, with `use_cache=False`
for forwards that declare this argument. The ANKA loss receives the unshifted
labels separately and applies the causal shift once. Full-vocabulary KL
requires matching student and teacher logits dimensions. Equal vocabulary
sizes alone do not establish tokenizer equivalence. The caller must ensure
identical token IDs, token ordering, and special-token semantics.

## Teacher Sampling

The sampling rate is a slot inclusion probability in `[0, 1]`. With eight
scheduled slots, rates `1`, `0.5`, `0.25`, `0.125`, and `0` select eight, four,
two, one, and zero distinct slots. For other sizes, when `rate × slot_count`
is fractional, its fractional part is the probability of rounding the count
up. The subset is drawn uniformly without replacement given that count.
This gives every slot the requested **marginal** inclusion probability, even
when some groups draw zero slots. The KL multiplier uses the marginal rate.
With `teacher_sampling=0.125` and one scheduled slot, the entire microbatch
is selected with probability `1/8` and the other groups draw zero slots.
With eight scheduled slots, exactly one slot is selected in every group.

Selection is determined by seed, zero-based group ID, and scheduled slot
count. The eight-slot, one-teacher configuration uses the historical
`AnkaV3.teacher_slot` sequence. Empty and human-only selected slots produce
zero KL and are left in the schedule. A zero rate or KL weight disables KL
and permits an omitted teacher. See `examples/teacher_sampling.py` in the source tree.

## Training Metrics

Each result contains detached scalar values and supports `to_dict()` for JSON.
Let `N` be the number of valid shifted CE targets and `p` the teacher slot
inclusion probability.

| Metric | Meaning |
| --- | --- |
| `loss`, `ce_loss` | Combined objective and CE sum divided by `N` |
| `kl_sum`, `kl_loss` | Observed, unweighted forward KL sum and that sum divided by `N` |
| `mean_teacher_kl` | Raw KL divided by covered synthetic targets, or `None` with no coverage |
| `weighted_kl_loss` | `kl_loss × kl_weight / p` when KL is enabled, otherwise zero |
| `valid_targets`, `human_targets`, `synthetic_targets` | Shifted target counts |
| `human_ratio` | Human targets divided by valid targets |
| `teacher_targets`, `teacher_coverage` | Covered synthetic targets and fraction of synthetic targets covered. Coverage is zero without synthetic targets. |
| `teacher_calls`, `selected_teacher_slots` | Teacher forwards and selected global slot indices, including empty selections |
| `teacher_inclusion_probability`, `group_id` | Marginal slot probability and the completed update ID |

Different floating-point reduction orders can introduce small rounding
differences between logged components and the combined loss. Each DDP rank
receives the same update-wide metrics. Counts, forward calls, and raw KL
are summed across ranks. Local backward contributions use the global CE
denominator and the actual rank count to compensate for gradient averaging.

## Checkpoint Integration

Save the guard state alongside the student and optimizer states. Recreate
the guard with matching configuration and a teacher restored by the caller.

~~~python
checkpoint = {
    "student": student.state_dict(),
    "optimizer": optimizer.state_dict(),
    "guard": guard.state_dict(),
}

# After recreating the objects and restoring the teacher.
student.load_state_dict(checkpoint["student"])
optimizer.load_state_dict(checkpoint["optimizer"])
guard.load_state_dict(checkpoint["guard"])
~~~

Guard state contains versioned configuration, seed, sampling algorithm, update
count, and the next group ID. The sampler derives its selections from these
values and the slot schedule. Restore the data order, slot layout, and any model
RNG state separately. An empty update or one that raises before completion leaves
the group counter unchanged. Schema version 2 includes `lr_multiplier` and
requires it to match the current guard. A dev5 schema version 1 checkpoint
can be restored with an explicit choice, such as
`guard.load_state_dict(checkpoint["guard"], legacy_lr_multiplier=1.0)` after
creating a guard with `lr_multiplier=1.0`. The next save uses schema version 2.
The optimizer state, including its saved learning rate, is restored separately.
Version 0.1.1 accepts compatible guard states from 0.1.0, 0.1.0.dev6 and
0.1.0.dev5. New saves carry version 0.1.1. Loading an old checkpoint does
not undo earlier training on incorrectly masked targets. Keep a copy of an older checkpoint
if you intend to resume with the earlier package.

## Research Scope and Limitations

The original ANKA study compared two ten-generation chains using
Qwen2.5-0.5B and Turkish Wiki-40B. The chains shared the first synthetic
dataset. Each chain then generated its own data, so later differences reflect
both the training method and the data generated in earlier generations.
The package tests check the implementation. They do not reproduce the
ten-generation experiment or establish effectiveness on other models.
Hybrid routing and configurable sampling are experimental software features.

All 78 source tests passed on Intel macOS. On one Tesla T4, the 0.1.1
candidate wheel passed the left-padding check that raised a warning in
0.1.0. In a separate test with pretrained Qwen2.5-0.5B, each training arm
ran two FP32 AdamW updates. Each arm produced the same final parameter
digest as its 0.1.0 counterpart. See `docs/VALIDATION.md` in the source distribution
for the exact scope. Multi-process NCCL training and Hugging Face Trainer
remain unverified.

### Bilge-9B R1 application

The [Bilge R1 study](https://github.com/enscanipek/anka-guard/blob/main/docs/BILGE_R1.md)
used the published 0.1.1 wheel for target routing, CE, forward KL and loss
normalization. An external loop managed PEFT adapters, FP16 base weights,
FP32 LoRA parameters and gradient scaling on two Tesla T4 GPUs in one process.
This application exercised the functional API. It did not validate
`AnkaGuard.train_step` with PEFT or distributed training.

R1 used separately managed Transformers 5.20.2 dependencies. The `hf` extra
for the Qwen2 example pins Transformers below 5. See the
[Research Atlas](https://huggingface.co/spaces/enscanipek/anka-guard)
for results and the [Bilge terms](https://bilge.gov.tr/license) for the model.

## Testing from source

For source tests, install PyTorch in the development environment if desired.
Intel macOS validation used PyTorch 2.2.2 and NumPy 1.x. Gloo tests require
local sockets. On macOS, `GLOO_SOCKET_IFNAME=lo0` selects loopback.

~~~sh
PYTHONPATH=src python -m unittest discover -s tests -v
ANKA_TEST_DDP=1 PYTHONPATH=src python -m unittest discover -s tests -v
~~~

## Citation

If you use this software in research, cite ANKA Guard and record the package
version, model revision and training configuration. The source distribution
includes `CITATION.cff` and `CHANGELOG.md`.

## License

ANKA Guard is distributed under the [Apache License, Version 2.0](https://www.apache.org/licenses/LICENSE-2.0).
The distribution includes the license text in `LICENSE`. Models, datasets and
other third-party materials referenced here remain subject to their own terms.
