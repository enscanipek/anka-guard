import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import unittest
from datetime import timedelta
from itertools import combinations
from pathlib import Path

from anka_guard import AnkaGuard, AnkaV3, TrainingExample, route_targets


class GuardConfigTest(unittest.TestCase):
    def test_default_lr_multiplier(self):
        guard = AnkaGuard()
        self.assertEqual(guard.lr_multiplier, 0.5)
        self.assertEqual(guard.adjusted_lr(2e-5), 1e-5)
        self.assertEqual(guard.configuration_summary()["lr_multiplier"], 0.5)

    def test_research_preset_lr_matches_recipe(self):
        guard = AnkaGuard.from_preset("anka-v3")
        recipe = AnkaV3()
        self.assertEqual(guard.lr_multiplier, 0.5)
        self.assertEqual(guard.adjusted_lr(recipe.baseline_peak_lr), recipe.peak_lr)
        self.assertEqual(guard.configuration_summary()["recommended_protected_peak_lr"], recipe.peak_lr)

    def test_custom_and_standard_lr(self):
        self.assertEqual(AnkaGuard(lr_multiplier=0.25).adjusted_lr(2e-5), 5e-6)
        self.assertEqual(AnkaGuard(lr_multiplier=1, teacher_sampling=0).adjusted_lr(2e-5), 2e-5)
        self.assertEqual(AnkaGuard(teacher_sampling=0).adjusted_lr(2e-5), 1e-5)
        self.assertEqual(AnkaGuard(kl_weight=0).adjusted_lr(2e-5), 1e-5)

    def test_invalid_lr_scalars_and_products(self):
        guard = AnkaGuard()
        for value in (True, False, 0, -1, float("nan"), float("inf"), -float("inf"),
                      "0.5", None, complex(0.5), 10**400):
            with self.subTest(value=value):
                with self.assertRaisesRegex(ValueError, "lr_multiplier"):
                    AnkaGuard(lr_multiplier=value)
                with self.assertRaisesRegex(ValueError, "base_lr"):
                    guard.adjusted_lr(value)
        for multiplier, base in ((2.0, 1.7e308), (0.5, 5e-324)):
            with self.assertRaisesRegex(ValueError, "adjusted learning rate"):
                AnkaGuard(lr_multiplier=multiplier).adjusted_lr(base)

    def test_checkpoint_requires_matching_lr_multiplier(self):
        state = AnkaGuard(lr_multiplier=0.75).state_dict()
        resumed = AnkaGuard(lr_multiplier=0.75)
        resumed.load_state_dict(json.loads(json.dumps(state)))
        self.assertEqual(resumed.state_dict(), state)
        other = AnkaGuard()
        with self.assertRaisesRegex(ValueError, "incompatible guard state: config"):
            other.load_state_dict(state)
        self.assertEqual(other.lr_multiplier, 0.5)

    def test_legacy_checkpoint_requires_explicit_lr_choice(self):
        guard = AnkaGuard(lr_multiplier=1.0)
        legacy = guard.state_dict()
        legacy["state_version"] = 1
        del legacy["config"]["lr_multiplier"]
        legacy.update(next_group_id=7, successful_updates=7)
        with self.assertRaisesRegex(ValueError, "explicit legacy_lr_multiplier"):
            guard.load_state_dict(legacy)
        with self.assertRaisesRegex(ValueError, "incompatible guard state: config"):
            guard.load_state_dict(legacy, legacy_lr_multiplier=0.5)
        self.assertEqual(guard.next_group_id, 0)
        guard.load_state_dict(legacy, legacy_lr_multiplier=1.0)
        new_state = guard.state_dict()
        self.assertEqual((new_state["state_version"], guard.next_group_id), (2, 7))
        self.assertEqual(new_state["config"]["lr_multiplier"], 1.0)
        self.assertNotIn("lr_multiplier", legacy["config"])

    def test_preset_configuration_separates_runtime_and_research(self):
        guard = AnkaGuard.from_preset("anka-v3")
        config = guard.configuration_summary()
        self.assertEqual(config["preset"], "anka-v3")
        self.assertEqual(config["mode"], "reference")
        self.assertEqual(config["seed"], 2204)
        self.assertEqual(config["kl_weight"], 0.25)
        self.assertEqual(config["temperature"], 1.0)
        self.assertEqual(config["teacher_sampling"], 0.125)
        self.assertEqual(config["baseline_peak_lr"], 2e-5)
        self.assertEqual(config["recommended_protected_peak_lr"], 1e-5)
        self.assertEqual(config["historical"], {
            "world_size": 2, "gradient_accumulation_steps": 4, "micro_batch_size": 2,
        })
        self.assertEqual(config["differences"]["world_size"], {"runtime": 1, "historical": 2})
        self.assertEqual(guard.configuration_summary(
            world_size=2, microsteps=4, micro_batch_size=2,
        )["differences"], {})
        self.assertTrue(AnkaGuard(mode="hybrid").configuration_summary()["experimental_hybrid"])

    def test_historical_slot_sequence_is_preserved(self):
        recipe = AnkaV3()
        for guard in (AnkaGuard.from_preset("anka-v3"), AnkaGuard(teacher_sampling=0.125)):
            self.assertEqual(
                [guard.select_teacher_slots(8, group_id=i) for i in range(24599)],
                [(recipe.teacher_slot(i),) for i in range(24599)],
            )

    def test_supported_sampling_rates_and_seed(self):
        for rate, count in ((1.0, 8), (0.5, 4), (0.25, 2), (0.125, 1), (0.0, 0)):
            with self.subTest(rate=rate):
                a = AnkaGuard(seed=9, teacher_sampling=rate)
                b = AnkaGuard(seed=9, teacher_sampling=rate)
                for group in range(16):
                    slots = a.select_teacher_slots(8, group_id=group)
                    self.assertEqual(slots, tuple(sorted(set(slots))))
                    self.assertTrue(set(slots) <= set(range(8)))
                    self.assertEqual(len(slots), count)
                    self.assertEqual(slots, b.select_teacher_slots(8, group_id=group))
                self.assertEqual(a.next_group_id, 0)
        a = AnkaGuard(seed=9, teacher_sampling=0.5)
        b = AnkaGuard(seed=19, teacher_sampling=0.5)
        self.assertNotEqual(
            [a.select_teacher_slots(8, group_id=i) for i in range(8)],
            [b.select_teacher_slots(8, group_id=i) for i in range(8)],
        )

    def test_fractional_count_uses_both_adjacent_sizes(self):
        guard = AnkaGuard(seed=72, teacher_sampling=0.25)
        slots = [guard.select_teacher_slots(6, group_id=i) for i in range(20)]
        self.assertEqual({len(selection) for selection in slots}, {1, 2})
        self.assertEqual(guard.configuration_summary()["teacher_inclusion_probability"], 0.25)

    def test_invalid_config_and_checkpoint_are_rejected(self):
        for kwargs in (
            {"kl_weight": -1}, {"kl_weight": float("nan")}, {"kl_weight": True},
            {"teacher_sampling": 1.1}, {"teacher_sampling": float("nan")},
            {"teacher_sampling": True}, {"seed": -1}, {"mode": "bogus"}, {"pad_token_id": -1},
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                AnkaGuard(**kwargs)
        with self.assertRaisesRegex(ValueError, "unknown ANKA preset"):
            AnkaGuard.from_preset("unknown")
        guard = AnkaGuard()
        state = guard.state_dict()
        for bad in (
            {**state, "config": {**state["config"], "seed": 2}},
            {**state, "config": {**state["config"], "teacher_sampling": 0.5}},
            {**state, "sampler": "other"}, {**state, "state_version": state["state_version"] + 1},
            {**state, "package_version": "0.1.0.dev4"},
            {**state, "next_group_id": True}, {**state, "successful_updates": 1},
        ):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                guard.load_state_dict(bad)
            self.assertEqual(guard.state_dict(), state)
        for kwargs in ({"slot_count": 0}, {"slot_count": 8, "group_id": -1}):
            with self.assertRaises(ValueError):
                guard.select_teacher_slots(**kwargs)

    def test_public_and_basic_api_import_without_torch(self):
        src = Path(__file__).resolve().parents[1] / "src"
        subprocess.run(
            [sys.executable, "-I", "-S", "-c",
             "import sys, importlib.util; sys.path.insert(0, sys.argv[1]); "
             "assert importlib.util.find_spec('torch') is None; "
             "from anka_guard import AnkaGuard, AnkaV3, TrainingExample, route_targets; "
             "assert AnkaV3().teacher_slot(0) == 4; "
             "assert AnkaGuard().next_group_id == 0; "
             "assert route_targets([1, 2], ['prompt', 'synthetic'], teacher_selected=False).labels == (-100, 2); "
             "assert 'torch' not in sys.modules",
             str(src)],
            check=True,
        )


if importlib.util.find_spec("torch") is not None:
    from copy import deepcopy

    import torch
    from torch.nn import functional as F

    from anka_guard.losses import anka_loss, forward_kl_sum
    from anka_guard.training import train_step
    from test_training import HUMAN, LR, LONG, MIXED, PAD, SHORT, assert_close, max_diff, models


def public_ddp_worker(rank, rendezvous):
    torch.set_num_threads(1)
    torch.distributed.init_process_group(
        "gloo", init_method=rendezvous, rank=rank, world_size=2, timeout=timedelta(seconds=30),
    )
    try:
        student, teacher = models()
        with torch.no_grad():
            student.head.bias[0] += 0.5
        serial_student = deepcopy(student)
        ddp_student = torch.nn.parallel.DistributedDataParallel(student)
        optimizer = torch.optim.SGD(ddp_student.parameters(), lr=LR)
        serial_optimizer = torch.optim.SGD(serial_student.parameters(), lr=LR)
        ddp = AnkaGuard(teacher=teacher, mode="hybrid", teacher_sampling=0.5, pad_token_id=PAD)
        serial = AnkaGuard(
            teacher=deepcopy(teacher), mode="hybrid", teacher_sampling=0.5, pad_token_id=PAD,
        )
        slots = [[LONG], [MIXED], [], [HUMAN]]
        result = ddp.train_step(
            student=ddp_student, optimizer=optimizer, microbatches=slots[rank::2], microsteps=2,
        )
        expected = serial.train_step(
            student=serial_student, optimizer=serial_optimizer, microbatches=slots,
        )
        assert result.selected_teacher_slots == expected.selected_teacher_slots
        assert result.teacher_calls == expected.teacher_calls
        assert result.teacher_targets == expected.teacher_targets
        assert result.valid_targets == expected.valid_targets == 8
        assert_close((result.loss, result.ce_loss, result.kl_loss),
                     (expected.loss, expected.ce_loss, expected.kl_loss))
        assert_close(max_diff(student, serial_student, gradients=True), 0.0)
        assert_close(max_diff(student, serial_student), 0.0)
    finally:
        torch.distributed.destroy_process_group()


@unittest.skipUnless(importlib.util.find_spec("torch") is not None, "PyTorch is optional")
class GuardTrainingTest(unittest.TestCase):
    def test_adjusted_lr_is_not_applied_again_in_training(self):
        student, _ = models()
        reference = deepcopy(student)
        guard = AnkaGuard(teacher_sampling=0.0, lr_multiplier=0.5, pad_token_id=PAD)
        optimizer = torch.optim.SGD(student.parameters(), lr=guard.adjusted_lr(0.2))
        before = guard.state_dict()
        self.assertEqual(guard.adjusted_lr(0.2), 0.1)
        self.assertEqual(guard.state_dict(), before)
        guard.train_step(student=student, optimizer=optimizer, batch=[SHORT])
        train_step(reference, torch.optim.SGD(reference.parameters(), lr=0.1), [[SHORT]], pad_token_id=PAD)
        self.assertEqual(optimizer.param_groups[0]["lr"], 0.1)
        self.assertEqual(max_diff(student, reference), 0.0)

    def test_scheduler_controls_optimizer_lr_in_hybrid_updates(self):
        student, teacher = models()
        guard = AnkaGuard(teacher=teacher, lr_multiplier=0.25, mode="hybrid", pad_token_id=PAD)
        optimizer = torch.optim.SGD(student.parameters(), lr=0.08)
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1, gamma=0.5)
        for rate in (0.08, 0.04):
            epoch = scheduler.last_epoch
            guard.train_step(student=student, optimizer=optimizer, batch=[MIXED])
            self.assertEqual(scheduler.last_epoch, epoch)
            self.assertEqual(optimizer.param_groups[0]["lr"], rate)
            scheduler.step()
            self.assertEqual(optimizer.param_groups[0]["lr"], rate / 2)

    def test_public_matches_low_level_for_ce_and_full_kl(self):
        for rate in (0.0, 1.0):
            with self.subTest(rate=rate):
                student, teacher = models()
                with torch.no_grad():
                    student.head.bias[0] += 0.4
                reference = deepcopy(student)
                optimizer = torch.optim.SGD(student.parameters(), lr=LR)
                batches = [[SHORT], [], [LONG, SHORT]]
                guard = AnkaGuard(teacher=teacher if rate else None, teacher_sampling=rate, pad_token_id=PAD)
                result = guard.train_step(student=student, optimizer=optimizer, microbatches=batches)
                expected = train_step(
                    reference, torch.optim.SGD(reference.parameters(), lr=LR), batches,
                    pad_token_id=PAD, teacher=deepcopy(teacher) if rate else None,
                )
                self.assertEqual((result.loss, result.ce_loss, result.kl_loss),
                                 (expected.loss, expected.ce_loss, expected.kl_loss))
                self.assertEqual(max_diff(student, reference), 0)
                self.assertEqual(max_diff(student, reference, gradients=True), 0)
                self.assertEqual(result.teacher_calls, 2 if rate else 0)
                self.assertEqual(result.group_id, 0)
                self.assertEqual(guard.successful_updates, 1)
                self.assertEqual(optimizer.param_groups[0]["lr"], LR)

    def test_hybrid_metrics_and_human_only_does_not_call_teacher(self):
        student, teacher = models()
        with torch.no_grad():
            student.head.bias[1] += 0.6
        guard = AnkaGuard(teacher=teacher, kl_weight=0.6, mode="hybrid", pad_token_id=PAD)
        optimizer = torch.optim.SGD(student.parameters(), lr=LR)
        result = guard.train_step(student=student, optimizer=optimizer, microbatches=[[MIXED], [HUMAN]])
        self.assertEqual((result.valid_targets, result.human_targets, result.synthetic_targets), (5, 3, 2))
        self.assertEqual((result.teacher_calls, result.teacher_targets, len(teacher.calls)), (1, 2, 1))
        self.assertEqual(result.human_ratio, 3 / 5)
        self.assertEqual(result.teacher_coverage, 1.0)
        self.assertGreater(result.kl_sum, 0)
        self.assertAlmostEqual(result.mean_teacher_kl, result.kl_sum / 2)
        self.assertAlmostEqual(result.kl_loss, result.kl_sum / 5)
        self.assertAlmostEqual(result.weighted_kl_loss, 0.6 * result.kl_loss)
        # Each microbatch rounds its own objective before the metrics are summed.
        self.assertAlmostEqual(result.loss, result.ce_loss + result.weighted_kl_loss,
                               delta=torch.finfo(torch.float32).eps)
        self.assertEqual(json.loads(json.dumps(result.to_dict(), allow_nan=False)), result.to_dict())
        result = guard.train_step(student=student, optimizer=optimizer, batch=[HUMAN])
        self.assertEqual(result.human_ratio, 1.0)
        self.assertEqual(result.teacher_coverage, 0.0)
        self.assertIsNone(result.mean_teacher_kl)
        self.assertEqual((result.teacher_calls, result.kl_loss, len(teacher.calls)), (0, 0, 1))

    def test_partial_sampling_probability_differs_from_target_coverage(self):
        student, teacher = models()
        with torch.no_grad():
            student.head.bias[1] += 0.6
        guard = AnkaGuard.from_preset("anka-v3", teacher=teacher, pad_token_id=PAD)
        batches = [[LONG], [SHORT], [], [], [SHORT]]
        actual = guard.train_step(
            student=student, optimizer=torch.optim.SGD(student.parameters(), lr=LR),
            microbatches=batches, microsteps=8,
        )
        self.assertEqual(actual.selected_teacher_slots, (4,))
        self.assertEqual(actual.synthetic_targets, 5)
        self.assertEqual(actual.teacher_targets, 1)
        self.assertEqual(actual.teacher_coverage, 1 / 5)
        self.assertEqual(actual.teacher_inclusion_probability, 1 / 8)
        self.assertEqual(actual.teacher_calls, 1)
        self.assertAlmostEqual(actual.weighted_kl_loss, 2 * actual.kl_loss)

    def test_missing_selected_slot_is_not_refilled(self):
        student, teacher = models()
        guard = AnkaGuard.from_preset("anka-v3", teacher=teacher, pad_token_id=PAD)
        result = guard.train_step(
            student=student, optimizer=torch.optim.SGD(student.parameters(), lr=LR),
            microbatches=[[SHORT], [], [LONG]], microsteps=8,
        )
        self.assertEqual(result.selected_teacher_slots, (4,))
        self.assertEqual(result.synthetic_targets, 4)
        self.assertEqual((result.teacher_targets, result.teacher_calls), (0, 0))
        self.assertEqual(teacher.calls, [])

    def test_fractional_single_batch_uses_marginal_probability(self):
        student, teacher = models()
        with torch.no_grad():
            student.head.bias[1] += 0.6
        guard = AnkaGuard(teacher=teacher, teacher_sampling=0.5, seed=72, pad_token_id=PAD)
        optimizer = torch.optim.SGD(student.parameters(), lr=LR)
        results = [guard.train_step(student=student, optimizer=optimizer, batch=[SHORT]) for _ in range(12)]
        self.assertEqual({result.teacher_calls for result in results}, {0, 1})
        for result in results:
            self.assertEqual(result.teacher_inclusion_probability, 0.5)
            self.assertAlmostEqual(result.weighted_kl_loss, 0.5 * result.kl_loss)

    def test_failed_updates_do_not_advance_state(self):
        student, teacher = models()
        guard = AnkaGuard(teacher=teacher, pad_token_id=PAD)
        optimizer = torch.optim.SGD(student.parameters(), lr=LR)
        for kwargs in ({"batch": [HUMAN]}, {"batch": []}, {"batch": [SHORT], "microbatches": []},
                       {"batch": [SHORT], "microsteps": 2}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                guard.train_step(student=student, optimizer=optimizer, **kwargs)
            self.assertEqual(guard.next_group_id, 0)
        with self.assertRaisesRegex(ValueError, "teacher is required"):
            AnkaGuard(pad_token_id=PAD).train_step(student=student, optimizer=optimizer, batch=[SHORT])
        with torch.no_grad():
            student.head.bias.fill_(float("nan"))
        with self.assertRaisesRegex(FloatingPointError, "non-finite"):
            guard.train_step(student=student, optimizer=optimizer, batch=[SHORT])
        self.assertEqual(guard.successful_updates, 0)
        self.assertEqual(optimizer.state_dict()["state"], {})
        self.assertTrue(torch.isnan(student.head.bias).all().item())

    def test_left_pad_only_target_does_not_advance_public_guard(self):
        student, teacher = models()
        guard = AnkaGuard(teacher=teacher, teacher_sampling=1.0, pad_token_id=PAD)
        opt = torch.optim.AdamW(student.parameters(), lr=LR)
        before = deepcopy(student.state_dict())
        item = TrainingExample([PAD, 3], ["pad", "synthetic"])
        with self.assertRaisesRegex(ValueError, "valid CE target"):
            guard.train_step(student=student, optimizer=opt, batch=[item])
        self.assertEqual((guard.next_group_id, guard.successful_updates), (0, 0))
        self.assertEqual(teacher.calls, [])
        self.assertEqual(opt.state_dict()["state"], {})
        for key, value in student.state_dict().items():
            self.assertTrue(torch.equal(value, before[key]))

    def test_checkpoint_resume_matches_uninterrupted_optimizer_updates(self):
        student, teacher = models()
        arguments = dict(teacher_sampling=0.5, seed=72, pad_token_id=PAD, mode="hybrid")
        guard = AnkaGuard(teacher=teacher, **arguments)
        optimizer = torch.optim.SGD(student.parameters(), lr=LR, momentum=0.8)
        batches = [[MIXED], [], [LONG], [HUMAN]]
        for _ in range(3):
            guard.train_step(student=student, optimizer=optimizer, microbatches=batches)

        actual = deepcopy(student)
        actual_optimizer = torch.optim.SGD(actual.parameters(), lr=LR, momentum=0.8)
        actual_optimizer.load_state_dict(deepcopy(optimizer.state_dict()))
        restored = AnkaGuard(teacher=deepcopy(teacher), **arguments)
        state = json.loads(json.dumps(guard.state_dict(), allow_nan=False))
        self.assertEqual(state["successful_updates"], 3)
        self.assertEqual(state["config"]["seed"], 72)
        restored.load_state_dict(state)
        for _ in range(4):
            expected = guard.train_step(student=student, optimizer=optimizer, microbatches=batches)
            result = restored.train_step(student=actual, optimizer=actual_optimizer, microbatches=batches)
            self.assertEqual(result, expected)
            self.assertEqual(max_diff(student, actual, gradients=True), 0)
        self.assertEqual(max_diff(student, actual), 0)
        self.assertEqual(restored.state_dict(), guard.state_dict())

    def test_exhaustive_uniform_sampling_matches_full_kl_in_expectation(self):
        # Unequal slot lengths include one empty slot. All selections have equal mass.
        counts = (1, 4, 0, 5, 2, 1, 3, 2)
        values = torch.arange(8 * 6 * 4, dtype=torch.float32).reshape(8, 6, 4)
        student = (values * 0.13).sin().requires_grad_()
        teacher = (values * 0.21).cos()
        labels = torch.tensor([[-100] + [0] * count + [-100] * (5 - count) for count in counts])
        valid = labels[:, 1:] != -100
        log_student = student[:, :-1][valid].log_softmax(-1)
        full = 0.25 * F.kl_div(
            log_student, teacher[:, :-1][valid].softmax(-1), reduction="sum",
        ) / sum(counts)
        full_grad, = torch.autograd.grad(full, student)
        all_kl = [forward_kl_sum(s[None], t[None], y[None], y[None] != -100)
                  for s, t, y in zip(student, teacher, labels)]
        max_loss_diff = max_grad_diff = 0.0
        for size in (1, 2, 4, 8):
            losses = [
                anka_loss(torch.zeros(()), sum(all_kl[i] for i in selection),
                          global_targets=sum(counts), teacher_inclusion_probability=size / 8)
                for selection in combinations(range(8), size)
            ]
            expected = torch.stack(losses).mean()
            grad, = torch.autograd.grad(expected, student, retain_graph=size < 8)
            assert_close(expected.detach().item(), full.detach().item())
            assert_close((grad - full_grad).abs().max().item(), 0.0)
            max_loss_diff = max(max_loss_diff, (expected - full).abs().item())
            max_grad_diff = max(max_grad_diff, (grad - full_grad).abs().max().item())
        print(f"\nExhaustive sampling max abs: loss={max_loss_diff:.9g}, gradient={max_grad_diff:.9g}")

    def test_ddp_public_metrics_and_general_sampling_match_serial_update(self):
        if os.environ.get("ANKA_TEST_DDP") != "1" or not torch.distributed.is_gloo_available():
            self.skipTest("set ANKA_TEST_DDP=1 on a host with Gloo and local sockets")
        with tempfile.TemporaryDirectory() as directory:
            rendezvous = (Path(directory) / "gloo").as_uri()
            torch.multiprocessing.spawn(public_ddp_worker, args=(rendezvous,), nprocs=2, join=True)
