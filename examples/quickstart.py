"""Compare the research preset and standard CE learning rates on CPU."""

from copy import deepcopy

import torch

from anka_guard import AnkaGuard, TrainingExample
from train_tiny import TinyCausalLM


def main():
    torch.manual_seed(7)
    student = TinyCausalLM()
    teacher = deepcopy(student)
    base_lr = 2e-5
    microbatches = [
        [TrainingExample([1, 4, 2], ["prompt", "synthetic", "synthetic"])],
        [], [], [],
        [TrainingExample([3, 2], ["prompt", "synthetic"])],
    ]
    guard = AnkaGuard.from_preset("anka-v3", teacher=teacher, pad_token_id=2)
    optimizer = torch.optim.AdamW(student.parameters(), lr=guard.adjusted_lr(base_lr))
    result = guard.train_step(student=student, optimizer=optimizer, microbatches=microbatches, microsteps=8)
    print(f"ANKA-v3 preset | LR {optimizer.param_groups[0]['lr']:g} | loss {result.loss:.6f}")

    student = deepcopy(teacher)
    baseline = AnkaGuard(teacher_sampling=0.0, lr_multiplier=1.0, pad_token_id=2)
    optimizer = torch.optim.AdamW(student.parameters(), lr=baseline.adjusted_lr(base_lr))
    result = baseline.train_step(
        student=student, optimizer=optimizer, microbatches=microbatches, microsteps=8,
    )
    print(f"Standard CE | LR {optimizer.param_groups[0]['lr']:g} | loss {result.loss:.6f}")


if __name__ == "__main__":
    main()
