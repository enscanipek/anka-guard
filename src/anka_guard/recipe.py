"""Frozen reference settings for the Wiki-40B TR ANKA-v3 experiment."""
from dataclasses import dataclass, field
from hashlib import sha256


@dataclass(frozen=True, slots=True)
class StepPlan:
    """Per-worker scalars, applied before gradient averaging across ranks."""
    use_teacher: bool
    ce_mean_weight: float
    forward_kl_sum_weight: float


def _index(name: str, value: int, limit: int | None = None) -> None:
    if type(value) is not int or value < 0 or (limit is not None and value >= limit):
        raise ValueError(f"out-of-range {name}: {value!r}")


@dataclass(frozen=True, slots=True)
class AnkaV3:
    """Reference profile, not a generic distributed trainer."""
    seed: int = 2204
    kl_weight: float = field(default=0.25, init=False)
    temperature: float = field(default=1.0, init=False)
    baseline_peak_lr: float = field(default=2e-5, init=False)
    world_size: int = field(default=2, init=False)
    accumulation_steps: int = field(default=4, init=False)
    micro_batch_size: int = field(default=2, init=False)

    def __post_init__(self):
        _index("seed", self.seed)

    @property
    def peak_lr(self) -> float:
        return self.baseline_peak_lr / 2

    @property
    def slots(self) -> int:
        return self.world_size * self.accumulation_steps

    def teacher_slot(self, group_id: int) -> int:
        """Select exactly one slot by zero-based group ID, including after resume."""
        _index("group_id", group_id)
        key = f"{self.seed}:m0-kl:{group_id}".encode()
        return sha256(key).digest()[0] % self.slots

    def plan(self, *, group_id: int, micro: int, rank: int,
             local_targets: int, global_targets: int) -> StepPlan:
        """Use valid shifted targets. The denominator spans all ranks and micros."""
        _index("micro", micro, self.accumulation_steps)
        _index("rank", rank, self.world_size)
        _index("global_targets", global_targets)
        if not global_targets:
            raise ValueError("global_targets must be positive")
        _index("local_targets", local_targets, global_targets + 1)
        slot = micro * self.world_size + rank
        active = self.teacher_slot(group_id) == slot and local_targets > 0
        return StepPlan(
            use_teacher=active,
            ce_mean_weight=self.world_size * local_targets / global_targets,
            forward_kl_sum_weight=(self.world_size * self.slots * self.kl_weight
                                   / global_targets if active else 0.0),
        )
