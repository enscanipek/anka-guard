"""Public training API and stateless teacher sampling."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, replace
from math import isfinite
from numbers import Real
from random import Random
from typing import TYPE_CHECKING

from .recipe import AnkaV3
from .routing import RoutingMode, TrainingExample

if TYPE_CHECKING:
    from torch.nn import Module
    from torch.optim import Optimizer


_VERSION = "0.1.1"
_STATE_VERSION = 2
_SAMPLER = "uniform-without-replacement-v1"
_REFERENCE = AnkaV3()


def _positive_finite(value: float, name: str) -> float:
    message = f"{name} must be a positive finite real number"
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(message)
    try:
        scaled = float(value)
    except OverflowError as error:
        raise ValueError(message) from error
    if not isfinite(scaled) or scaled <= 0:
        raise ValueError(message)
    return scaled


@dataclass(frozen=True, slots=True)
class _Config:
    mode: RoutingMode
    seed: int
    kl_weight: float
    teacher_sampling: float
    lr_multiplier: float
    pad_token_id: int
    preset: str | None


@dataclass(frozen=True, slots=True)
class AnkaGuardResult:
    """Detached update metrics, aggregated across ranks for a DDP student."""

    loss: float
    ce_loss: float
    kl_loss: float
    kl_sum: float
    mean_teacher_kl: float | None
    weighted_kl_loss: float
    valid_targets: int
    human_targets: int
    synthetic_targets: int
    teacher_targets: int
    human_ratio: float
    teacher_calls: int
    teacher_coverage: float
    teacher_inclusion_probability: float
    selected_teacher_slots: tuple[int, ...]
    group_id: int

    def to_dict(self) -> dict[str, object]:
        """Return the metrics as JSON-compatible values."""
        result = asdict(self)
        result["selected_teacher_slots"] = list(self.selected_teacher_slots)
        return result


class AnkaGuard:
    """Coordinate tagged data, a fixed teacher, and one optimizer step per group.

    Hybrid routing and configurable sampling are experimental. The caller
    owns the models, data mixture, padding ID, and optimizer learning rate.
    """

    def __init__(
        self,
        *,
        teacher: Module | None = None,
        kl_weight: float = _REFERENCE.kl_weight,
        teacher_sampling: float = 1.0,
        lr_multiplier: float = 0.5,
        mode: RoutingMode = "reference",
        seed: int = _REFERENCE.seed,
        pad_token_id: int = 0,
    ) -> None:
        if mode not in ("reference", "hybrid"):
            raise ValueError("mode must be 'reference' or 'hybrid'")
        if type(kl_weight) not in (int, float) or not isfinite(kl_weight) or kl_weight < 0:
            raise ValueError("kl_weight must be finite and non-negative")
        if type(teacher_sampling) not in (int, float) or not 0 <= teacher_sampling <= 1:
            raise ValueError("teacher_sampling must be between 0 and 1")
        if type(pad_token_id) is not int or pad_token_id < 0:
            raise ValueError("pad_token_id must be a non-negative integer")
        self._recipe = AnkaV3(seed=seed)
        self._config = _Config(
            mode, seed, float(kl_weight), float(teacher_sampling),
            _positive_finite(lr_multiplier, "lr_multiplier"), pad_token_id, None,
        )
        self._teacher = teacher
        self._next_group_id = 0

    @classmethod
    def from_preset(
        cls, name: str, *, teacher: Module | None = None, pad_token_id: int = 0,
    ) -> AnkaGuard:
        """Build the historical ANKA-v3 research configuration."""
        if name != "anka-v3":
            raise ValueError(f"unknown ANKA preset: {name!r}")
        guard = cls(
            teacher=teacher, kl_weight=_REFERENCE.kl_weight,
            teacher_sampling=1 / _REFERENCE.slots, seed=_REFERENCE.seed, pad_token_id=pad_token_id,
            lr_multiplier=_REFERENCE.peak_lr / _REFERENCE.baseline_peak_lr,
        )
        guard._config = replace(guard._config, preset=name)
        return guard

    @property
    def lr_multiplier(self) -> float:
        """Return the multiplier used for explicit learning-rate calculations."""
        return self._config.lr_multiplier

    def adjusted_lr(self, base_lr: float) -> float:
        """Calculate a suggested LR from an unadjusted base without changing training state."""
        return _positive_finite(
            _positive_finite(base_lr, "base_lr") * self.lr_multiplier, "adjusted learning rate",
        )

    @property
    def next_group_id(self) -> int:
        """Return the zero-based ID of the next successful optimizer update."""
        return self._next_group_id

    @property
    def successful_updates(self) -> int:
        """Return the number of completed optimizer updates."""
        return self._next_group_id

    @property
    def _probability(self) -> float:
        return self._config.teacher_sampling if self._config.kl_weight else 0.0

    def select_teacher_slots(self, slot_count: int, *, group_id: int | None = None) -> tuple[int, ...]:
        """Return ordered global slot indices for a group without changing state.

        When the requested count is fractional, randomize its cardinality
        between floor and ceiling before drawing a uniform subset. The
        marginal inclusion probability of each slot is the configured rate.
        """
        if type(slot_count) is not int or slot_count <= 0:
            raise ValueError("slot_count must be a positive integer")
        group_id = self.next_group_id if group_id is None else group_id
        if type(group_id) is not int or group_id < 0:
            raise ValueError("group_id must be a non-negative integer")
        rate = self._probability
        if rate == 0:
            return ()
        if rate == 1:
            return tuple(range(slot_count))
        if slot_count == self._recipe.slots and rate == 1 / self._recipe.slots:
            return (self._recipe.teacher_slot(group_id),)

        rng = Random(f"anka-guard:{_SAMPLER}:{self._config.seed}:{group_id}:{slot_count}")
        numerator, denominator = rate.as_integer_ratio()
        size, remainder = divmod(slot_count * numerator, denominator)
        if remainder and rng.randrange(denominator) < remainder:
            size += 1
        return tuple(sorted(rng.sample(range(slot_count), size)))

    def configuration_summary(
        self, *, world_size: int = 1, microsteps: int = 1, micro_batch_size: int | None = None,
    ) -> dict[str, object]:
        """Describe the runtime layout and LR recommendation without inspecting an optimizer."""
        for name, value in (("world_size", world_size), ("microsteps", microsteps),
                            ("micro_batch_size", micro_batch_size)):
            if name == "micro_batch_size" and value is None:
                continue
            if type(value) is not int or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        runtime = {
            "world_size": world_size, "gradient_accumulation_steps": microsteps,
            "micro_batch_size": micro_batch_size,
        }
        summary = {
            **asdict(self._config), "temperature": _REFERENCE.temperature,
            "teacher_inclusion_probability": self._probability, "runtime": runtime,
            "experimental_hybrid": self._config.mode == "hybrid",
        }
        if self._config.preset:
            historical = {
                "world_size": _REFERENCE.world_size,
                "gradient_accumulation_steps": _REFERENCE.accumulation_steps,
                "micro_batch_size": _REFERENCE.micro_batch_size,
            }
            summary.update(
                historical=historical, baseline_peak_lr=_REFERENCE.baseline_peak_lr,
                recommended_protected_peak_lr=self.adjusted_lr(_REFERENCE.baseline_peak_lr),
                differences={
                    key: {"runtime": value, "historical": historical[key]}
                    for key, value in runtime.items() if value != historical[key]
                },
            )
        return summary

    def train_step(
        self,
        *,
        student: Module,
        optimizer: Optimizer,
        batch: Sequence[TrainingExample] | None = None,
        microbatches: Sequence[Sequence[TrainingExample]] | None = None,
        microsteps: int | None = None,
    ) -> AnkaGuardResult:
        """Train one update from one batch or an ordered list of microbatches.

        Use microsteps to retain omitted trailing slots. All DDP ranks must
        use the same config, group ID, and scheduled microsteps. General DDP
        requires explicit microsteps with microbatches. The research preset
        defaults to four with microbatches on DDP.
        Models follow the contract of anka_guard.training.train_step.
        """
        from .training import _parallel_layout, _train_update

        if (batch is None) == (microbatches is None):
            raise ValueError("provide exactly one of batch or microbatches")
        if batch is not None and microsteps is not None and microsteps != 1:
            raise ValueError("use microbatches when scheduling more than one microstep")
        batches = (batch,) if batch is not None else microbatches
        group, world_size, rank = _parallel_layout(student)
        if microsteps is None:
            if group is None or batch is not None:
                microsteps = len(batches)
            elif self._config.preset:
                microsteps = _REFERENCE.accumulation_steps
            else:
                raise ValueError("DDP microbatches require an explicit microsteps schedule")
        if type(microsteps) is not int or microsteps <= 0:
            raise ValueError("microsteps must be a positive integer")

        group_id = self.next_group_id
        selected = self.select_teacher_slots(microsteps * world_size, group_id=group_id)
        metrics = _train_update(
            student, optimizer, batches, pad_token_id=self._config.pad_token_id,
            teacher=self._teacher if self._probability else None, mode=self._config.mode,
            selected={slot // world_size for slot in selected if slot % world_size == rank},
            slot_count=microsteps, probability=self._probability, kl_weight=self._config.kl_weight,
            group=group, rank_count=world_size,
        )
        valid = metrics.human_targets + metrics.synthetic_targets
        synthetic = metrics.synthetic_targets
        covered = metrics.kl_targets
        result = AnkaGuardResult(
            loss=metrics.loss, ce_loss=metrics.ce_loss, kl_loss=metrics.kl_loss,
            kl_sum=metrics.kl_sum, mean_teacher_kl=metrics.kl_sum / covered if covered else None,
            weighted_kl_loss=metrics.weighted_kl_loss, valid_targets=valid,
            human_targets=metrics.human_targets, synthetic_targets=synthetic,
            teacher_targets=covered, human_ratio=metrics.human_targets / valid,
            teacher_calls=metrics.teacher_calls, teacher_coverage=covered / synthetic if synthetic else 0.0,
            teacher_inclusion_probability=self._probability, selected_teacher_slots=selected,
            group_id=group_id,
        )
        self._next_group_id += 1
        return result

    def state_dict(self) -> dict[str, object]:
        """Save the configuration and next group without model or optimizer state."""
        return {
            "state_version": _STATE_VERSION, "package_version": _VERSION, "sampler": _SAMPLER,
            "config": asdict(self._config), "next_group_id": self.next_group_id,
            "successful_updates": self.successful_updates,
        }

    def load_state_dict(
        self, state: Mapping[str, object], *, legacy_lr_multiplier: float | None = None,
    ) -> None:
        """Restore a snapshot. Explicitly choose a multiplier for schema version 1."""
        if not isinstance(state, Mapping):
            raise ValueError("guard state must be a mapping")
        expected = self.state_dict()
        if state.get("package_version") not in (_VERSION, "0.1.0", "0.1.0.dev6", "0.1.0.dev5"):
            raise ValueError("incompatible guard state: package_version")
        if state.get("sampler") != expected["sampler"]:
            raise ValueError("incompatible guard state: sampler")
        version = state.get("state_version")
        config = state.get("config")
        if type(version) is not int or version not in (1, _STATE_VERSION):
            raise ValueError("incompatible guard state: state_version")
        if version == 1:
            if legacy_lr_multiplier is None:
                raise ValueError("schema version 1 requires an explicit legacy_lr_multiplier")
            if not isinstance(config, Mapping) or "lr_multiplier" in config:
                raise ValueError("incompatible guard state: config")
            config = {**config, "lr_multiplier": _positive_finite(legacy_lr_multiplier, "legacy_lr_multiplier")}
        elif legacy_lr_multiplier is not None:
            raise ValueError("legacy_lr_multiplier applies only to schema version 1")
        if not isinstance(config, Mapping) or config != expected["config"]:
            raise ValueError("incompatible guard state: config")
        _positive_finite(config["lr_multiplier"], "lr_multiplier")
        next_id = state.get("next_group_id")
        updates = state.get("successful_updates")
        if type(next_id) is not int or next_id < 0 or type(updates) is not int or updates != next_id:
            raise ValueError("guard state has invalid update counters")
        self._next_group_id = next_id
