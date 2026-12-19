"""Train a locally initialized Qwen2 model with the ANKA-v3 preset."""

import os
from copy import deepcopy

os.environ.setdefault("HF_HUB_OFFLINE", "1")

import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

from anka_guard import AnkaGuard, TrainingExample


def tiny_qwen():
    """Create a CPU causal model without loading pretrained assets."""
    return Qwen2ForCausalLM(Qwen2Config(
        vocab_size=128, hidden_size=64, intermediate_size=128,
        num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
        max_position_embeddings=128, attention_dropout=0.0,
        bos_token_id=1, eos_token_id=2, pad_token_id=2, use_cache=False,
        attn_implementation="eager",
    ))


def main():
    torch.manual_seed(7)
    torch.set_num_threads(1)
    student = tiny_qwen()
    teacher = deepcopy(student)
    guard = AnkaGuard.from_preset("anka-v3", teacher=teacher, pad_token_id=2)
    optimizer = torch.optim.AdamW(student.parameters(), lr=guard.adjusted_lr(2e-5))
    microbatches = [
        [TrainingExample([1, 7, 10, 2], ["prompt", "prompt", "synthetic", "synthetic"])],
        [], [], [],
        [TrainingExample([1, 23, 2, 2], ["prompt", "synthetic", "synthetic", "pad"])],
        [TrainingExample([1, 42, 25, 2], ["prompt", "synthetic", "synthetic", "synthetic"])],
    ]

    for _ in range(3):
        result = guard.train_step(
            student=student, optimizer=optimizer, microbatches=microbatches, microsteps=8,
        )
        print(f"Group {result.group_id} | loss {result.loss:.7f} | KL sum {result.kl_sum:.7g} "
              f"| teacher slots {result.selected_teacher_slots} | calls {result.teacher_calls}")


if __name__ == "__main__":
    main()
