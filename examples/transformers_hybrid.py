"""Train tiny Qwen2 on explicit human and synthetic targets in hybrid mode."""

from copy import deepcopy

from transformers_quickstart import tiny_qwen

import torch

from anka_guard import AnkaGuard, TrainingExample


def main():
    torch.manual_seed(7)
    torch.set_num_threads(1)
    student = tiny_qwen()
    guard = AnkaGuard(teacher=deepcopy(student), mode="hybrid", pad_token_id=2)
    optimizer = torch.optim.AdamW(student.parameters(), lr=guard.adjusted_lr(0.02))
    batch = [
        TrainingExample([1, 8, 2], ["prompt", "human", "human"]),
        TrainingExample([1, 9, 10, 2, 2], ["prompt", "prompt", "synthetic", "synthetic", "pad"]),
    ]

    for _ in range(3):
        result = guard.train_step(student=student, optimizer=optimizer, batch=batch)
        print(f"Group {result.group_id} | CE {result.ce_loss:.6f} | KL {result.kl_loss:.6f} "
              f"| human ratio {result.human_ratio:.2f} | teacher targets {result.teacher_targets}")


if __name__ == "__main__":
    main()
