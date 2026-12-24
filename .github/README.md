**English** · [Türkçe](README.tr.md)

![ANKA Guard — Fixed-teacher training with PyTorch](assets/header.svg)

[![Version 0.1.1 alpha](assets/version.svg)](../CHANGELOG.md)
[![Python 3.10 or later](assets/python.svg)](../pyproject.toml)
[![78 tests passed on macOS with 0.1.1](assets/tests.svg)](#validation)
[![Tesla T4 check passed on the 0.1.1 candidate](assets/gpu.svg)](../docs/VALIDATION.md)
[![Apache 2.0 license](assets/license.svg)](../LICENSE)

**Can a language model keep learning from synthetic text while preserving what it learned from human writing?** ANKA Guard provides a PyTorch training step to compare standard cross-entropy (CE) training with an approach that combines CE and forward Kullback–Leibler (KL) divergence regularization using a frozen teacher model.

[Quick start](#quick-start) · [Training guide](../README.md) · [Examples](../examples) · [Validation](#validation) · [Bilge R1](../docs/BILGE_R1.md) · [Research team](#research-team)

## How ANKA-v3 works

Each generation starts from the same model trained on human text, **M₀**. The previous generation supplies synthetic continuations. Human-written prompts provide context. The reference experiment introduces no new human-written targets and replays no earlier human targets.

![All valid synthetic targets contribute CE. One of eight microbatches also contributes forward KL from a frozen teacher. Both signals update the student initialized from M0.](assets/training.svg)

At each selected position, the teacher and student see the same prefix. Cross-entropy rewards the token that actually appeared. Forward KL compares the two distributions over the entire vocabulary, so alternatives that never appeared in the continuation can still influence the update.

## Quick start

From the repository root, install the Transformers extra and run a small CPU example. The example initializes a tiny Qwen2 model locally and needs no downloaded model weights.

```bash
python -m pip install ".[hf]"
python examples/transformers_quickstart.py
```

### Use your own model

Start with a student, an independent frozen teacher and a shared tokenizer. Tag the tokens in each [training example](../examples/transformers_quickstart.py) before the causal shift. Pass a list of microbatches for one optimizer update.

```python
import torch
from anka_guard import AnkaGuard

guard = AnkaGuard.from_preset("anka-v3", teacher=teacher, pad_token_id=pad_id)
optimizer = torch.optim.AdamW(student.parameters(), lr=guard.adjusted_lr(2e-5))

result = guard.train_step(
    student=student, optimizer=optimizer, microbatches=microbatches
)
print(result.ce_loss, result.weighted_kl_loss, result.teacher_calls)
```

The preset halves the base learning rate to `1e-5` when you call `adjusted_lr`. It uses a KL weight of 0.25 and samples one of eight scheduled microbatches uniformly. With a single microbatch the chance of selection is 1/8. You control text generation, initialization across generations, scheduling and evaluation.

| Target source | Reference mode | Experimental hybrid mode |
| --- | --- | --- |
| Synthetic continuation | CE and sampled KL | CE and sampled KL |
| Human continuation | Rejected | CE only |
| Prompt or padding | Excluded from loss | Excluded from loss |

See [hybrid training](../examples/hybrid_training.py), [teacher sampling](../examples/teacher_sampling.py) and the [checkpoint guide](../README.md#checkpoint-integration).

## Validation

| Build | Environment | Checks |
| --- | --- | --- |
| 0.1.1 | Intel macOS · CPU | All 78 tests passed, including two Gloo tests with two processes each. |
| 0.1.1 candidate | Kaggle · Tesla T4 | Left-padding regression passed. Final weights matched 0.1.0 within each arm on eight prompted examples. |
| 0.1.0 | Intel macOS · CPU | 70 tests passed, including two-process Gloo, Transformers integration and checkpoint compatibility |
| 0.1.0 | Kaggle · Tesla T4 | Core checks passed. A separate left-padding diagnostic produced `PASS_WITH_WARNING`. |
| 0.1.0.dev6 | Kaggle · Tesla T4 | Small-model numerical checks and two FP32 optimizer updates per arm on pretrained Qwen2.5-0.5B |

The [validation record](../docs/VALIDATION.md) includes the 0.1.1 candidate and earlier GPU runs. In 0.1.1, a token immediately after padding is excluded from CE and KL. The checks above cover package behavior. The Bilge run below used selected loss functions in a custom loop. Multi-process NCCL training remains unverified.

## Research context

ANKA stands for *Adaptif Nesil Koruma Algoritması*. The original study followed two training chains for ten generations using Qwen2.5-0.5B and Turkish Wiki-40B. After sharing the first synthetic dataset, each chain generated its own training text. Later differences therefore reflect both the update rule and the text produced by earlier generations.

The software checks verify implementation behavior. They do not establish an effect on model collapse, factual retention or acquisition of new knowledge.

### Bilge-9B transfer study

We used ANKA Guard 0.1.1 in a LoRA training loop on two Tesla T4 GPUs. After three generations, validation perplexity was **28.92 for Guard** and **206.56 for Collapse**, compared with **18.90 at M0**. Severe repetition still affected 654 of 1,000 Guard completions. Guard combined frozen-teacher KL with half the control learning rate.

[Bilge R1 integration and results](../docs/BILGE_R1.md) · [Research Atlas](https://huggingface.co/spaces/enscanipek/anka-guard) · [Model collection](https://huggingface.co/collections/enscanipek/anka-guard-model-collapse-mitigation) · [Built with Bilge](https://bilge.gov.tr/license)

## Research team

ANKA Guard was developed as part of ANKA, a student research project prepared for the TÜBİTAK 2204-A High School Students Research Projects Competition.

| Student researcher | Main responsibilities |
| --- | --- |
| **Enes K. Canipek** | Developing language models and running the ANKA experiments |
| **İdil Vera Eroğlu** | Collaborating on model development and providing technical support during ANKA experiments |
| **Musab Civan** | Contributing to the literature review on model collapse and training with synthetic data |

All three students checked their assigned factual preference items against the source passages.

**Project Advisor:** Nefize Nal

## Acknowledgements

We thank **Dr. Nihal İnce** of Eskişehir Technical University for her feedback on the experimental design, scoring of the factual preference tests and assessment of statistical uncertainty in model comparisons.

[Cite the software](../CITATION.cff) · [Changelog](../CHANGELOG.md) · [Apache License 2.0](../LICENSE)
