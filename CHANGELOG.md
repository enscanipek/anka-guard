# Changelog

## 0.1.0

- Package the ANKA-v3 preset, source-aware routing and a PyTorch training
  step for causal language models. The caller provides a fixed teacher,
  the student, a training batch and an optimizer.
- Preserve the learning rate, sampling and loss calculations used in
  0.1.0.dev6. Keep experimental hybrid training opt-in.
- Read compatible guard states from 0.1.0.dev6 and 0.1.0.dev5. Schema 1
  requires an explicit legacy learning rate multiplier. New snapshots
  use schema 2 and record version 0.1.0.
- Include citation metadata and a description of the validation runs.

## 0.1.0.dev6

- Add support for Transformers outputs with a logits attribute.
- Test small Qwen2 and GPT-2 configurations and distribute the preview
  through TestPyPI.
