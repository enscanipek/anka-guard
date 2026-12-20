"""Source-aware target masks for a single causal language modeling sequence."""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal


TokenSource = Literal["prompt", "human", "synthetic", "pad"]
RoutingMode = Literal["reference", "hybrid"]
_SOURCES = ("prompt", "human", "synthetic", "pad")


@dataclass(frozen=True, slots=True)
class TrainingExample:
    """A token sequence and its explicit source tags, before the causal shift."""

    tokens: Sequence[int]
    sources: Sequence[TokenSource]


@dataclass(frozen=True, slots=True)
class TargetRouting:
    """Unshifted masks and valid target counts for one sequence."""

    labels: tuple[int, ...]
    kl_mask: tuple[bool, ...]
    human_targets: int
    synthetic_targets: int

    @property
    def human_ratio(self) -> float | None:
        """Return the human share of valid targets, or None for zero targets."""
        total = self.human_targets + self.synthetic_targets
        return self.human_targets / total if total else None

    @property
    def use_teacher(self) -> bool:
        """Return whether this sequence has any selected KL targets."""
        return any(self.kl_mask)


def route_targets(
    tokens: Sequence[int],
    sources: Sequence[TokenSource],
    *,
    teacher_selected: bool,
    mode: RoutingMode = "reference",
) -> TargetRouting:
    """Route explicitly tagged targets using an already selected teacher slot.

    Tokens must be non-negative integers. Only prompt, human, synthetic and
    pad are accepted as sources. Continuations must be truncated at the first
    EOS before routing. Source tags distinguish EOS from padding.

    Targets require a previous non-padding position immediately to their left.
    Prompts may supply that context but are never targets. Padding is ignored.
    Reference mode rejects valid human targets. Hybrid mode routes human
    targets to CE only. At integration time, match logit t with masks at t+1.
    Zero local targets are valid. Update-wide validation belongs to the caller.

    Raises ValueError for invalid inputs.
    """
    if mode not in ("reference", "hybrid"):
        raise ValueError("mode must be 'reference' or 'hybrid'")
    if type(teacher_selected) is not bool:
        raise ValueError("teacher_selected must be a bool")
    for name, sequence in (("tokens", tokens), ("sources", sources)):
        if not isinstance(sequence, Sequence) or isinstance(sequence, (str, bytes, bytearray)):
            raise ValueError(f"{name} must be a sequence of items")
    if len(tokens) != len(sources):
        raise ValueError("tokens and sources must have the same length")

    labels = []
    kl_mask = []
    human_targets = synthetic_targets = 0
    for position, (token, source) in enumerate(zip(tokens, sources)):
        if type(token) is not int or token < 0:
            raise ValueError(f"token at position {position} must be a non-negative integer")
        if not isinstance(source, str) or source not in _SOURCES:
            raise ValueError(f"unknown source at position {position}: {source!r}")

        has_context = position > 0 and sources[position - 1] != "pad"
        is_human = has_context and source == "human"
        is_synthetic = has_context and source == "synthetic"
        if is_human and mode == "reference":
            raise ValueError("human targets require explicit hybrid mode")
        human_targets += is_human
        synthetic_targets += is_synthetic
        labels.append(token if is_human or is_synthetic else -100)
        kl_mask.append(teacher_selected and is_synthetic)

    return TargetRouting(tuple(labels), tuple(kl_mask), human_targets, synthetic_targets)
