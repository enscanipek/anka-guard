"""Optional PyTorch loss primitives for unshifted ANKA target tensors."""

import math
from typing import NamedTuple

import torch
from torch import Tensor
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from .recipe import AnkaV3


_REFERENCE_KL_WEIGHT = AnkaV3().kl_weight


class TargetCounts(NamedTuple):
    """Local counts after the causal shift."""

    ce: int
    kl: int


def _valid_targets(labels: Tensor) -> Tensor:
    if labels.ndim != 2 or labels.dtype != torch.long:
        raise ValueError("labels must be a torch.long tensor of shape [batch, time]")
    return labels[:, 1:] != -100


def _kl_targets(labels: Tensor, valid: Tensor, kl_mask: Tensor) -> Tensor:
    if kl_mask.shape != labels.shape or kl_mask.dtype != torch.bool:
        raise ValueError("kl_mask must be a torch.bool tensor with the labels shape")
    if kl_mask.device != labels.device:
        raise ValueError("kl_mask and labels must be on the same device")
    return valid & kl_mask[:, 1:]


def _validate_student(student: Tensor, labels: Tensor) -> None:
    if student.ndim != 3 or student.shape[:2] != labels.shape or student.shape[-1] == 0:
        raise ValueError("student logits must have shape [batch, time, vocabulary] matching labels")
    if not student.is_floating_point():
        raise ValueError("student logits must be floating point")
    if student.device != labels.device:
        raise ValueError("student logits and labels must be on the same device")


def count_targets(labels: Tensor, kl_mask: Tensor | None = None) -> TargetCounts:
    """Count valid CE targets and, with a mask, selected KL targets.

    Supply unshifted batched labels and a boolean mask from target routing.
    The first position and labels equal to -100 are excluded from both counts.
    Sum CE counts across the update to obtain the normalization denominator.
    """
    valid = _valid_targets(labels)
    kl = 0 if kl_mask is None else int(_kl_targets(labels, valid, kl_mask).sum().item())
    return TargetCounts(ce=int(valid.sum().item()), kl=kl)


def causal_ce_sum(student: Tensor, labels: Tensor) -> Tensor:
    """Sum CE at valid targets, pairing logit t with unshifted label t+1.

    Half and bfloat16 logits are promoted to float32 for CE. An empty local
    sequence or batch yields a scalar zero connected to the student graph.
    """
    valid = _valid_targets(labels)
    _validate_student(student, labels)
    logits = student[:, :-1][valid]
    if logits.dtype in (torch.float16, torch.bfloat16):
        logits = logits.float()
    return F.cross_entropy(logits, labels[:, 1:][valid], reduction="sum")


def _forward_kl_piece(student: Tensor, teacher: Tensor, rows: Tensor, times: Tensor) -> Tensor:
    log_teacher = teacher.to(student.device, dtype=torch.float32).log_softmax(-1)
    log_student = student[rows, times].float().log_softmax(-1)
    return (log_teacher.exp() * (log_teacher - log_student)).sum()


def forward_kl_sum(
    student: Tensor, teacher: Tensor | None, labels: Tensor, kl_mask: Tensor,
) -> Tensor:
    """Sum float32 KL(teacher || student) at selected causal targets.

    Supply the explicit unshifted KL mask from routing. Ignored labels are
    excluded even if their mask entries are true. Teacher logits may be None
    when there are no selected targets. Otherwise both logits tensors must
    share a shape and vocabulary ordering. The caller should run the teacher
    model under no_grad. This function detaches its logits as well.
    """
    valid = _valid_targets(labels)
    _validate_student(student, labels)
    rows, times = torch.where(_kl_targets(labels, valid, kl_mask))
    if teacher is not None:
        if teacher.ndim == 3 and teacher.shape[-1] != student.shape[-1]:
            raise ValueError(
                f"teacher logits vocabulary size {teacher.shape[-1]} does not match "
                f"student logits vocabulary size {student.shape[-1]}"
            )
        if teacher.shape != student.shape or not teacher.is_floating_point():
            raise ValueError("teacher logits must be floating point and match the student shape")

    total = student[:, :0].sum(dtype=torch.float32)
    if rows.numel() == 0:
        return total
    if teacher is None:
        raise ValueError("teacher logits are required when KL targets are selected")

    teacher = teacher.detach()
    teacher_rows, teacher_times = rows.to(teacher.device), times.to(teacher.device)
    # Preserve the M10 chunk size and reduction order.
    for start in range(0, rows.numel(), 16):
        chunk = slice(start, start + 16)
        total = total + checkpoint(
            _forward_kl_piece, student, teacher[teacher_rows[chunk], teacher_times[chunk]],
            rows[chunk], times[chunk], use_reentrant=False, preserve_rng_state=False,
        )
    return total


def anka_loss(
    ce_sum: Tensor,
    kl_sum: Tensor,
    *,
    global_targets: int,
    gradient_average_size: int = 1,
    teacher_inclusion_probability: float = 1.0,
    kl_weight: float = _REFERENCE_KL_WEIGHT,
) -> Tensor:
    """Combine local sums with update-wide token normalization and a KL weight.

    Set gradient_average_size to the number of replicas whose gradients are
    averaged. Set teacher_inclusion_probability to the slot inclusion
    probability. Use a zero KL sum for an unselected slot. The single-device
    defaults assume no gradient averaging and full KL coverage. Accumulate
    local contributions without an additional division by microsteps.
    """
    return _normalized_loss(
        ce_sum, kl_sum, global_targets=global_targets,
        gradient_average_size=gradient_average_size,
        teacher_inclusion_probability=teacher_inclusion_probability,
        kl_weight=kl_weight,
    )[0]


def _normalized_loss(
    ce_sum: Tensor,
    kl_sum: Tensor,
    *,
    global_targets: int,
    gradient_average_size: int,
    teacher_inclusion_probability: float,
    kl_weight: float,
) -> tuple[Tensor, Tensor]:
    if type(global_targets) is not int or global_targets <= 0:
        raise ValueError("global_targets must be a positive integer")
    if type(gradient_average_size) is not int or gradient_average_size <= 0:
        raise ValueError("gradient_average_size must be a positive integer")
    if not math.isfinite(teacher_inclusion_probability) or not 0 < teacher_inclusion_probability <= 1:
        raise ValueError("teacher_inclusion_probability must be in (0, 1]")
    if not math.isfinite(kl_weight) or kl_weight < 0:
        raise ValueError("kl_weight must be finite and non-negative")
    if ce_sum.ndim != 0 or kl_sum.ndim != 0:
        raise ValueError("ce_sum and kl_sum must be scalar tensors")

    scale = gradient_average_size / global_targets
    weighted_kl = kl_sum * (scale * (kl_weight / teacher_inclusion_probability))
    return ce_sum * scale + weighted_kl, weighted_kl
