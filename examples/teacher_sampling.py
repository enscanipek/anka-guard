"""Inspect and run configurable teacher sampling with an incomplete schedule."""

from copy import deepcopy

import torch

from anka_guard import AnkaGuard, TrainingExample
from train_tiny import TinyCausalLM


def main():
    torch.manual_seed(7)
    student = TinyCausalLM()
    teacher = deepcopy(student)
    guard = AnkaGuard(teacher=teacher, teacher_sampling=0.25, pad_token_id=2)
    optimizer = torch.optim.SGD(student.parameters(), lr=0.07)
    short = TrainingExample([1, 2], ["prompt", "synthetic"])
    long = TrainingExample([3, 4, 5, 2], ["prompt", "synthetic", "synthetic", "synthetic"])
    microbatches = [[short], [], [long], [short], [], [long]]

    for rate in (1.0, 0.5, 0.25, 0.125, 0.0):
        preview = AnkaGuard(teacher_sampling=rate)
        print(f"Rate {rate:.3f} | group 0 slots {preview.select_teacher_slots(8)}")
    preview = AnkaGuard(teacher_sampling=0.125)
    for slots in (1, 8):
        selections = [len(preview.select_teacher_slots(slots, group_id=i)) for i in range(8)]
        print(f"Rate 0.125 | {slots} scheduled | selected counts in groups 0–7: {selections}")
    for _ in range(2):
        result = guard.train_step(
            student=student, optimizer=optimizer, microbatches=microbatches, microsteps=8,
        )
        print(
            f"Group {result.group_id} | slots {result.selected_teacher_slots} "
            f"| inclusion {result.teacher_inclusion_probability:.2%} "
            f"| synthetic targets covered {result.teacher_coverage:.2%}"
        )


if __name__ == "__main__":
    main()
