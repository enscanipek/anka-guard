"""Run three CPU updates with a toy causal model and explicit target sources."""

from copy import deepcopy

import torch
from torch import nn

from anka_guard.training import TrainingExample, train_step


class TinyCausalLM(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(6, 4)
        self.head = nn.Linear(4, 6)

    def forward(self, input_ids, attention_mask):
        context = (self.embedding(input_ids) * attention_mask.unsqueeze(-1)).cumsum(dim=1)
        return self.head(context)


def max_parameter_change(model, initial):
    return max(
        (parameter.detach() - start).abs().max().item()
        for parameter, start in zip(model.parameters(), initial)
    )


def main():
    torch.manual_seed(7)
    student = TinyCausalLM()
    teacher = deepcopy(student)
    student_initial = [parameter.detach().clone() for parameter in student.parameters()]
    teacher_initial = [parameter.detach().clone() for parameter in teacher.parameters()]
    optimizer = torch.optim.SGD(student.parameters(), lr=0.07)
    batches = [
        [TrainingExample([1, 4, 2], ["prompt", "human", "human"])],
        [TrainingExample([3, 4, 2, 2], ["prompt", "synthetic", "synthetic", "pad"])],
    ]

    for step in range(1, 4):
        result = train_step(student, optimizer, batches, pad_token_id=2, teacher=teacher, mode="hybrid")
        print(
            f"Update {step} | CE {result.ce_loss:.6f} | Forward KL {result.kl_loss:.6f} "
            f"| Combined {result.loss:.6f}"
        )
        print(
            f"  Human targets {result.human_targets} | Synthetic targets {result.synthetic_targets} "
            f"| KL targets {result.kl_targets} | Teacher calls {result.teacher_calls}"
        )
        print(
            f"  Max change from start | Student {max_parameter_change(student, student_initial):.6f} "
            f"| Teacher {max_parameter_change(teacher, teacher_initial):.6f}"
        )


if __name__ == "__main__":
    main()
