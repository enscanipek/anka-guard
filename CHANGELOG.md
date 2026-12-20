# Changelog

## 0.1.1

- Exclude tokens immediately following padding from CE, forward KL and
  target counts. In prompt-free left-padded rows, the first real token
  supplies context only. A real prompt can still predict the first target.
- Load compatible 0.1.0 guard states and retain the next teacher slot.
  This does not undo previous optimizer updates.
- Keep the training recipe, sampler, loss normalization and checkpoint
  schema unchanged.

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
