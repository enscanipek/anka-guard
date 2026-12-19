"""Mix explicitly tagged targets using the experimental hybrid profile."""

from copy import deepcopy
import json

import torch

from anka_guard import AnkaGuard, TrainingExample
from train_tiny import TinyCausalLM


def main():
    torch.manual_seed(7)
    student = TinyCausalLM()
    teacher = deepcopy(student)
    guard = AnkaGuard(teacher=teacher, mode="hybrid", lr_multiplier=0.7, pad_token_id=2)
    optimizer = torch.optim.SGD(student.parameters(), lr=guard.adjusted_lr(0.1))
    microbatches = [
        [TrainingExample([1, 4, 2], ["prompt", "human", "human"])],
        [TrainingExample([3, 4, 2, 2], ["prompt", "synthetic", "synthetic", "pad"])],
    ]
    for _ in range(2):
        result = guard.train_step(student=student, optimizer=optimizer, microbatches=microbatches)
    print(json.dumps(result.to_dict(), indent=2))


if __name__ == "__main__":
    main()
