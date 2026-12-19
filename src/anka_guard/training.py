"""Optional PyTorch optimizer steps for source-tagged causal training."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from inspect import Parameter, signature
from math import isfinite

import torch
from torch import Tensor, distributed, nn
from torch.nn.parallel import DistributedDataParallel
from torch.optim import Optimizer

from .losses import _normalized_loss, causal_ce_sum, forward_kl_sum
from .recipe import AnkaV3
from .routing import RoutingMode, TrainingExample, route_targets


@dataclass(frozen=True, slots=True)
class TrainStepResult:
    """Update-wide metrics. CE and unweighted KL are divided by the CE target count."""

    ce_loss: float
    kl_loss: float
    loss: float
    human_targets: int
    synthetic_targets: int
    kl_targets: int
    teacher_calls: int
    kl_sum: float = 0.0
    weighted_kl_loss: float = 0.0


@dataclass(frozen=True, slots=True)
class _Batch:
    tokens: Tensor
    attention: Tensor
    labels: Tensor
    kl_mask: Tensor
    human: int
    synthetic: int
    kl_targets: int


def _pack(
    examples: Sequence[TrainingExample], selected: bool, mode: RoutingMode,
    pad: int, device: torch.device,
) -> _Batch:
    routed = []
    for example in examples:
        targets = route_targets(example.tokens, example.sources, teacher_selected=selected, mode=mode)
        if targets.human_targets + targets.synthetic_targets:
            routed.append((example, targets))

    if not routed:
        # Match the DDP backward schedule with a finite dummy forward and no targets.
        tokens = torch.full((1, 2), pad, dtype=torch.long, device=device)
        return _Batch(
            tokens, torch.ones_like(tokens, dtype=torch.bool), torch.full_like(tokens, -100),
            torch.zeros_like(tokens, dtype=torch.bool), 0, 0, 0,
        )

    width = max(len(example.tokens) for example, _ in routed)
    tokens, attention, labels, kl_mask = [], [], [], []
    for example, targets in routed:
        missing = width - len(example.tokens)
        tokens.append([*example.tokens, *([pad] * missing)])
        attention.append([source != "pad" for source in example.sources] + [False] * missing)
        labels.append([*targets.labels, *([-100] * missing)])
        kl_mask.append([*targets.kl_mask, *([False] * missing)])

    return _Batch(
        torch.tensor(tokens, dtype=torch.long, device=device),
        torch.tensor(attention, dtype=torch.bool, device=device),
        torch.tensor(labels, dtype=torch.long, device=device),
        torch.tensor(kl_mask, dtype=torch.bool, device=device),
        sum(targets.human_targets for _, targets in routed),
        sum(targets.synthetic_targets for _, targets in routed),
        sum(sum(targets.kl_mask) for _, targets in routed),
    )


def _storage_keys(module: nn.Module) -> set[tuple[torch.device, int]]:
    return {
        (tensor.device, tensor.untyped_storage().data_ptr())
        for tensor in (*module.parameters(), *module.buffers())
        if tensor.numel()
    }


def _parallel_layout(student: nn.Module) -> tuple[distributed.ProcessGroup | None, int, int]:
    if isinstance(student, DistributedDataParallel):
        group = student.process_group
        return group, distributed.get_world_size(group), distributed.get_rank(group)
    return None, 1, 0


def _logits_forward(model: nn.Module) -> Callable[[Tensor, Tensor], Tensor]:
    underlying = model.module if isinstance(model, DistributedDataParallel) else model
    try:
        parameters = signature(underlying.forward).parameters
    except (TypeError, ValueError):
        parameters = {}
    keywords = {
        name for name, parameter in parameters.items()
        if parameter.kind in (Parameter.POSITIONAL_OR_KEYWORD, Parameter.KEYWORD_ONLY)
    }
    named_inputs = {"input_ids", "attention_mask"} <= keywords
    cache_options = {"use_cache": False} if "use_cache" in keywords else {}

    def forward(input_ids: Tensor, attention_mask: Tensor) -> Tensor:
        if named_inputs:
            output = model(input_ids=input_ids, attention_mask=attention_mask, **cache_options)
        else:
            output = model(input_ids, attention_mask, **cache_options)
        logits = output if isinstance(output, Tensor) else getattr(output, "logits", None)
        if not isinstance(logits, Tensor):
            raise ValueError("model must return a logits tensor or an output with tensor .logits")
        return logits

    return forward


def train_step(
    student: nn.Module,
    optimizer: Optimizer,
    microbatches: Sequence[Sequence[TrainingExample]],
    *,
    pad_token_id: int,
    teacher: nn.Module | None = None,
    mode: RoutingMode = "reference",
    teacher_slot: int | None = None,
    historical_group_id: int | None = None,
    recipe: AnkaV3 = AnkaV3(),
) -> TrainStepResult:
    """Run one optimizer update using the supplied models and optimizer.

    Models accept (input_ids, attention_mask) and return a tensor or an
    output with .logits of shape [batch, time, vocabulary]. Named inputs
    are passed by keyword when supported. A declared use_cache parameter
    is set to False. The mask is boolean and includes all non-pad
    inputs, including prompts. Models implement their own causal attention.
    Both models must be initialized on the student's local device, with the
    same vocabulary ordering. Their parameters and buffers must be independent.
    Only student parameters may belong to the optimizer, which must support
    step() without a closure. The student is put
    in train mode. A called teacher is put in eval mode and run under no_grad.

    On one device, omitting teacher gives CE alone. Providing teacher selects
    every microbatch by default. An explicit teacher_slot selects one index
    with inclusion probability 1 / len(microbatches). Keep explicit empty
    slots in that schedule, including for incomplete updates.

    For the historical schedule, supply a DistributedDataParallel student
    and the same historical_group_id on both ranks. Each rank passes its
    local microbatches in order. Omitted trailing slots are treated as empty.
    The recipe selects the global teacher slot. A teacher is required on the
    selected rank when that slot has synthetic targets. Both ranks receive
    update-wide metrics. The caller partitions examples and manages the
    process group. Call without external gradient accumulation or DDP join.
    """
    is_ddp = isinstance(student, DistributedDataParallel)
    historical = historical_group_id is not None
    if historical != is_ddp:
        raise ValueError("historical_group_id and a DistributedDataParallel student are required together")

    group, rank_count, rank = _parallel_layout(student)
    if historical:
        if rank_count != recipe.world_size:
            raise ValueError("the historical schedule requires two DDP ranks")
        if teacher_slot is not None:
            raise ValueError("the historical schedule selects the teacher slot from the recipe")
        selected_slot = recipe.teacher_slot(historical_group_id)
        slot_count = recipe.accumulation_steps
        selected = {selected_slot // rank_count} if selected_slot % rank_count == rank else set()
        probability = 1 / recipe.slots
    else:
        slot_count = len(microbatches)
        if teacher_slot is None:
            selected = set(range(slot_count)) if teacher is not None else set()
            probability = 1.0
        else:
            if type(teacher_slot) is not int or not 0 <= teacher_slot < slot_count or teacher is None:
                raise ValueError("teacher_slot requires a teacher and a valid local slot index")
            selected = {teacher_slot}
            probability = 1 / slot_count

    return _train_update(
        student, optimizer, microbatches, pad_token_id=pad_token_id, teacher=teacher,
        mode=mode, selected=selected, slot_count=slot_count, probability=probability,
        kl_weight=recipe.kl_weight, group=group, rank_count=rank_count,
        max_examples=recipe.micro_batch_size if historical else None,
    )


def _train_update(
    student: nn.Module,
    optimizer: Optimizer,
    microbatches: Sequence[Sequence[TrainingExample]],
    *,
    pad_token_id: int,
    teacher: nn.Module | None,
    mode: RoutingMode,
    selected: set[int],
    slot_count: int,
    probability: float,
    kl_weight: float,
    group: distributed.ProcessGroup | None,
    rank_count: int,
    max_examples: int | None = None,
) -> TrainStepResult:
    student_parameters = tuple(student.parameters())
    if not student_parameters:
        raise ValueError("student must have parameters")
    device = student_parameters[0].device
    batches: list[_Batch] = []
    validation_error = None
    try:
        if type(pad_token_id) is not int or pad_token_id < 0:
            raise ValueError("pad_token_id must be a non-negative integer")
        if mode not in ("reference", "hybrid"):
            raise ValueError("mode must be 'reference' or 'hybrid'")
        if isinstance(teacher, DistributedDataParallel):
            raise ValueError("teacher must be a local module without DDP collectives")
        if max_examples is not None and (
            len(microbatches) > slot_count or any(len(batch) > max_examples for batch in microbatches)
        ):
            raise ValueError("the historical schedule allows four local slots of at most two examples")
        if len(microbatches) > slot_count:
            raise ValueError("microbatches exceed the number of scheduled local slots")
        student_parameter_ids = {id(parameter) for parameter in student_parameters}
        if any(
            id(parameter) not in student_parameter_ids
            for params in optimizer.param_groups for parameter in params["params"]
        ):
            raise ValueError("optimizer must contain only student parameters")
        if teacher is not None and (teacher is student or _storage_keys(student) & _storage_keys(teacher)):
            raise ValueError("teacher and student must have independent parameter and buffer storage")

        for micro in range(slot_count):
            examples = microbatches[micro] if micro < len(microbatches) else ()
            batches.append(_pack(examples, micro in selected, mode, pad_token_id, device))
        if teacher is None and any(batch.kl_targets for batch in batches):
            raise ValueError("a teacher is required on the rank with selected synthetic targets")
    except (AttributeError, TypeError, ValueError) as error:
        validation_error = error

    counts = torch.tensor(
        [
            sum(batch.human for batch in batches), sum(batch.synthetic for batch in batches),
            sum(batch.kl_targets for batch in batches), int(validation_error is not None),
        ],
        device=device, dtype=torch.long,
    )
    if group is not None:
        distributed.all_reduce(counts, group=group)
    human, synthetic, kl_targets, errors = counts.tolist()
    if validation_error is not None:
        raise validation_error
    if errors:
        raise ValueError("another rank reported invalid training inputs")
    total = human + synthetic
    if not total:
        raise ValueError("the update must contain at least one valid CE target")

    student.train()
    student.zero_grad(set_to_none=True)
    student_forward = _logits_forward(student)
    teacher_forward = (
        _logits_forward(teacher)
        if teacher is not None and any(batch.kl_targets for batch in batches) else None
    )
    ce_sum = kl_sum = loss_sum = weighted_sum = 0.0
    calls = 0
    for batch in batches:
        if group is None and not (batch.human or batch.synthetic):
            continue
        logits = student_forward(batch.tokens, batch.attention)
        teacher_logits = None
        if batch.kl_targets:
            teacher.eval()
            with torch.no_grad():
                teacher_logits = teacher_forward(batch.tokens, batch.attention)
            calls += 1
        ce = causal_ce_sum(logits, batch.labels)
        kl = forward_kl_sum(logits, teacher_logits, batch.labels, batch.kl_mask)
        loss, weighted = _normalized_loss(
            ce, kl, global_targets=total, gradient_average_size=rank_count,
            teacher_inclusion_probability=probability or 1.0, kl_weight=kl_weight,
        )
        loss.backward()
        ce_sum += ce.detach().item()
        kl_sum += kl.detach().item()
        loss_sum += loss.detach().item()
        weighted_sum += weighted.detach().item()

    if group is not None:
        metrics = torch.tensor(
            [ce_sum, kl_sum, loss_sum, weighted_sum, calls], dtype=torch.float64, device=device,
        )
        distributed.all_reduce(metrics, group=group)
        ce_sum, kl_sum, loss_sum, weighted_sum, calls = metrics.tolist()
    if not isfinite(loss_sum):
        raise FloatingPointError("the update loss is non-finite")
    optimizer.step()
    return TrainStepResult(
        ce_sum / total, kl_sum / total, loss_sum / rank_count,
        human, synthetic, kl_targets, int(calls), kl_sum, weighted_sum / rank_count,
    )
