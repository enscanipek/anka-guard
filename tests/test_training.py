import os
import tempfile
import unittest
from copy import deepcopy
from datetime import timedelta
from pathlib import Path

try:
    import torch
except ModuleNotFoundError as error:
    if error.name != "torch":
        raise
    raise unittest.SkipTest("PyTorch is required for the optional training tests") from error

from torch import distributed, nn
from torch.nn import functional as F
from torch.nn.parallel import DistributedDataParallel

from anka_guard.training import TrainingExample, train_step


# Float32 batch, per-example, and rank reductions use different summation orders.
TOL = 8 * torch.finfo(torch.float32).eps
LR = 0.09
PAD = 2
SHORT = TrainingExample([1, 2, 2], ["prompt", "synthetic", "pad"])
LONG = TrainingExample([1, 3, 4, 5, 2], ["prompt", "prompt", "synthetic", "synthetic", "synthetic"])
HUMAN = TrainingExample([3, 1, 2], ["prompt", "human", "human"])
MIXED = TrainingExample([4, 1, 5, 2, 2], ["prompt", "human", "synthetic", "synthetic", "pad"])


class CausalLM(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = nn.Embedding(6, 4)
        self.head = nn.Linear(4, 6)
        self.calls = []
        self.register_buffer("train_forwards", torch.zeros((), dtype=torch.long))

    def forward(self, tokens, attention):
        self.calls.append((self.training, torch.is_grad_enabled(), tokens.clone(), attention.clone()))
        if self.training:
            self.train_forwards.add_(1)
        context = (self.embed(tokens) * attention[..., None]).cumsum(1)
        return self.head(context)


def models():
    torch.manual_seed(72)
    student = CausalLM()
    return student, deepcopy(student)


def direct_step(student, optimizer, microbatches, teacher=None, selected=None, probability=1):
    """Independent per-example forward, explicit targets, and one global backward."""
    ce_terms, kl_terms = [], []
    optimizer.zero_grad(set_to_none=True)
    if teacher is not None:
        teacher.eval()
    for slot, examples in enumerate(microbatches):
        for example in examples:
            tokens = torch.tensor([example.tokens])
            attention = torch.tensor([[source != "pad" for source in example.sources]])
            logits = student(tokens, attention)[0]
            ce_positions = [
                index for index, source in enumerate(example.sources)
                if index > 0 and example.sources[index - 1] != "pad"
                and source in ("human", "synthetic")
            ]
            kl_positions = [index for index in ce_positions if example.sources[index] == "synthetic"]
            for index in ce_positions:
                ce_terms.append(-F.log_softmax(logits[index - 1], dim=-1)[example.tokens[index]])
            if teacher is not None and kl_positions and (selected is None or slot == selected):
                with torch.no_grad():
                    expected = teacher(tokens, attention)[0]
                positions = torch.tensor(kl_positions) - 1
                kl_terms.append(F.kl_div(
                    F.log_softmax(logits[positions], dim=-1),
                    F.softmax(expected[positions], dim=-1),
                    reduction="sum",
                ))
    n = len(ce_terms)
    ce = torch.stack(ce_terms).mean()
    kl = sum(kl_terms, torch.zeros(())) / n
    loss = ce + (0.25 / probability) * kl
    loss.backward()
    optimizer.step()
    return ce.item(), kl.item(), loss.item()


def max_diff(actual, expected, *, gradients=False):
    return max(
        ((a.grad - b.grad) if gradients else (a - b)).detach().abs().max().item()
        for a, b in zip(actual.parameters(), expected.parameters())
    )


def assert_close(actual, expected):
    torch.testing.assert_close(
        torch.as_tensor(actual, dtype=torch.float64), torch.as_tensor(expected, dtype=torch.float64),
        rtol=TOL, atol=TOL,
    )


def ddp_worker(rank, rendezvous):
    torch.set_num_threads(1)
    distributed.init_process_group(
        "gloo", init_method=rendezvous, rank=rank, world_size=2, timeout=timedelta(seconds=30),
    )
    try:
        student, teacher = models()
        with torch.no_grad():
            student.head.bias[0] += 0.5
        reference = deepcopy(student)
        reference_teacher = deepcopy(teacher)
        ddp = DistributedDataParallel(student)
        optimizer = torch.optim.SGD(ddp.parameters(), lr=LR)
        reference_optimizer = torch.optim.SGD(reference.parameters(), lr=LR)
        # The selected slot for group 0 is rank 0, micro 2. Its first
        # batch has two examples. In the next update it is missing entirely.
        updates = (
            ([SHORT], [], [SHORT, LONG], [], [SHORT, LONG], [LONG], [], []),
            ([SHORT], [LONG], [LONG], [], [], [], [], []),
        )
        differences = [0.0, 0.0, 0.0]
        for global_slots, expected_calls, expected_kl in zip(updates, (1, 0), (4, 0)):
            local = list(global_slots[rank::2])
            while local and not local[-1]:
                local.pop()
            previous_calls = len(teacher.calls)
            actual = train_step(
                ddp, optimizer, local, pad_token_id=PAD, teacher=teacher if rank == 0 else None,
                historical_group_id=0,
            )
            expected = direct_step(
                reference, reference_optimizer, global_slots, reference_teacher,
                selected=4, probability=1 / 8,
            )
            losses = (actual.ce_loss, actual.kl_loss, actual.loss)
            assert_close(losses, expected)
            assert actual.teacher_calls == expected_calls
            assert actual.kl_targets == expected_kl
            assert (actual.kl_loss > 0) if expected_kl else (actual.kl_loss == 0)
            assert actual.synthetic_targets == (12 if expected_calls else 7)
            assert len(teacher.calls) - previous_calls == (expected_calls if rank == 0 else 0)
            assert all(parameter.grad is None for parameter in teacher.parameters())
            assert int(teacher.train_forwards) == 0
            differences[0] = max(differences[0], abs(actual.loss - expected[2]))
            differences[1] = max(differences[1], max_diff(student, reference, gradients=True))
            differences[2] = max(differences[2], max_diff(student, reference))
            assert_close(differences, (0.0, 0.0, 0.0))
        if rank == 0:
            print("\nDDP max abs: loss=%.9g, gradient=%.9g, parameter=%.9g" % tuple(differences))
    finally:
        distributed.destroy_process_group()


class TrainingTest(unittest.TestCase):
    def test_ce_step_uses_every_target_and_keeps_optimizer_lr(self):
        student, _ = models()
        reference = deepcopy(student)
        optimizer = torch.optim.SGD(student.parameters(), lr=LR)
        reference_optimizer = torch.optim.SGD(reference.parameters(), lr=LR)
        batches = [[SHORT, LONG], [], [SHORT]]
        actual = train_step(student, optimizer, batches, pad_token_id=PAD)
        expected = direct_step(reference, reference_optimizer, batches)
        assert_close((actual.ce_loss, actual.kl_loss, actual.loss), expected)
        assert_close(max_diff(student, reference, gradients=True), 0)
        assert_close(max_diff(student, reference), 0)
        self.assertEqual((actual.synthetic_targets, actual.kl_targets, actual.teacher_calls), (5, 0, 0))
        self.assertEqual(optimizer.param_groups[0]["lr"], LR)
        self.assertEqual(len(student.calls), 2)
        # EOS and pad have identical ids but different attention and target status.
        _, _, tokens, attention = student.calls[0]
        self.assertEqual(tokens[0].tolist(), [1, 2, 2, 2, 2])
        self.assertEqual(attention[0].tolist(), [True, True, False, False, False])

    def test_reference_anka_across_multiple_updates_from_identical_models(self):
        student, teacher = models()
        reference = deepcopy(student)
        teacher_start = deepcopy(teacher)
        baseline = deepcopy(student)
        optimizer = torch.optim.SGD(student.parameters(), lr=LR)
        reference_optimizer = torch.optim.SGD(reference.parameters(), lr=LR)
        baseline_optimizer = torch.optim.SGD(baseline.parameters(), lr=LR)
        batches = [[SHORT, LONG], [SHORT]]
        differences = [0.0, 0.0, 0.0]
        for step in range(4):
            actual = train_step(student, optimizer, batches, pad_token_id=PAD, teacher=teacher)
            expected = direct_step(reference, reference_optimizer, batches, teacher_start)
            train_step(baseline, baseline_optimizer, batches, pad_token_id=PAD)
            assert_close((actual.ce_loss, actual.kl_loss, actual.loss), expected)
            differences[0] = max(differences[0], abs(actual.loss - expected[2]))
            differences[1] = max(differences[1], max_diff(student, reference, gradients=True))
            differences[2] = max(differences[2], max_diff(student, reference))
            assert_close(differences, (0.0, 0.0, 0.0))
            self.assertEqual((actual.human_targets, actual.synthetic_targets, actual.kl_targets), (0, 5, 5))
            self.assertEqual(actual.teacher_calls, 2)
            if step == 0:
                assert_close(actual.kl_loss, 0)
                assert_close(max_diff(student, baseline), 0)
            else:
                self.assertGreater(actual.kl_loss, 1e-6)
        self.assertGreater(max_diff(student, baseline), 1e-5)
        self.assertGreater(max_diff(student, teacher), 0)
        self.assertEqual(max_diff(teacher, teacher_start), 0)
        self.assertEqual(teacher.train_forwards.item(), 0)
        self.assertTrue(all(not training and not grad for training, grad, *_ in teacher.calls))
        self.assertTrue(all(p.grad is None for p in teacher.parameters()))
        print("\nSingle-device max abs: loss=%.9g, gradient=%.9g, parameter=%.9g" % tuple(differences))

    def test_left_padding_matches_unpadded_reference_for_masked_cumsum_model(self):
        student, teacher = models()
        with torch.no_grad():
            student.head.bias[0] += 0.5
        ref = deepcopy(student)
        left = TrainingExample([PAD, 3, 4], ["pad", "synthetic", "synthetic"])
        plain = TrainingExample([3, 4], ["synthetic", "synthetic"])
        actual = train_step(
            student, torch.optim.SGD(student.parameters(), lr=LR), [[left]],
            pad_token_id=PAD, teacher=teacher,
        )
        expected = direct_step(ref, torch.optim.SGD(ref.parameters(), lr=LR), [[plain]], deepcopy(teacher))
        self.assertEqual((actual.synthetic_targets, actual.kl_targets, actual.teacher_calls), (1, 1, 1))
        self.assertGreater(actual.kl_loss, 0)
        assert_close((actual.ce_loss, actual.kl_loss, actual.loss), expected)
        assert_close(max_diff(student, ref, gradients=True), 0)
        assert_close(max_diff(student, ref), 0)

    def test_selected_slot_with_only_one_left_padded_token_does_not_call_teacher(self):
        student, teacher = models()
        empty = TrainingExample([PAD, 3], ["pad", "synthetic"])
        opt = torch.optim.SGD(student.parameters(), lr=LR)
        actual = train_step(student, opt, [[empty], [SHORT]], pad_token_id=PAD,
                            teacher=teacher, teacher_slot=0)
        self.assertEqual((actual.synthetic_targets, actual.kl_targets, actual.teacher_calls), (1, 0, 0))
        self.assertFalse(teacher.calls)
        with self.assertRaisesRegex(ValueError, "at least one valid CE target"):
            train_step(student, opt, [[empty]], pad_token_id=PAD, teacher=teacher)

    def test_human_only_hybrid_uses_ce_without_calling_teacher(self):
        student, teacher = models()
        reference = deepcopy(student)
        actual = train_step(
            student, torch.optim.SGD(student.parameters(), lr=LR), [[HUMAN]],
            pad_token_id=PAD, teacher=teacher, mode="hybrid",
        )
        expected = direct_step(reference, torch.optim.SGD(reference.parameters(), lr=LR), [[HUMAN]])
        self.assertEqual((actual.human_targets, actual.synthetic_targets, actual.kl_targets), (2, 0, 0))
        self.assertEqual(actual.teacher_calls, 0)
        self.assertEqual(teacher.calls, [])
        assert_close((actual.ce_loss, actual.kl_loss, actual.loss), expected)

    def test_hybrid_kl_only_for_selected_synthetic_targets(self):
        student, teacher = models()
        with torch.no_grad():
            student.head.bias[0] += 0.5
        reference = deepcopy(student)
        batches = [[SHORT], [MIXED, HUMAN], []]
        actual = train_step(
            student, torch.optim.SGD(student.parameters(), lr=LR), batches,
            pad_token_id=PAD, teacher=teacher, mode="hybrid", teacher_slot=1,
        )
        expected = direct_step(
            reference, torch.optim.SGD(reference.parameters(), lr=LR), batches,
            deepcopy(teacher), selected=1, probability=1 / 3,
        )
        assert_close((actual.ce_loss, actual.kl_loss, actual.loss), expected)
        assert_close(max_diff(student, reference, gradients=True), 0)
        assert_close(max_diff(student, reference), 0)
        self.assertEqual((actual.human_targets, actual.synthetic_targets, actual.kl_targets), (3, 3, 2))
        self.assertEqual(actual.teacher_calls, 1)
        self.assertEqual(len(teacher.calls), 1)
        self.assertGreater(actual.kl_loss, 0)

    def test_empty_selected_slot_is_not_resampled(self):
        student, teacher = models()
        actual = train_step(
            student, torch.optim.SGD(student.parameters(), lr=LR), [[SHORT], [], [LONG], []],
            teacher=teacher, pad_token_id=PAD, teacher_slot=3,
        )
        self.assertEqual((actual.synthetic_targets, actual.kl_targets, actual.teacher_calls), (4, 0, 0))
        self.assertEqual(teacher.calls, [])
        self.assertEqual(actual.kl_loss, 0)

    def test_gradient_accumulation_matches_one_batch(self):
        accumulated, teacher = models()
        with torch.no_grad():
            accumulated.head.bias[3] += 0.8
        combined = deepcopy(accumulated)
        stepped = []
        for student, batches in ((accumulated, [[SHORT], [], [LONG]]), (combined, [[SHORT, LONG]])):
            stepped.append(train_step(
                student, torch.optim.SGD(student.parameters(), lr=LR), batches,
                teacher=teacher, pad_token_id=PAD,
            ))
        a, b = stepped
        assert_close((a.ce_loss, a.kl_loss, a.loss), (b.ce_loss, b.kl_loss, b.loss))
        assert_close(max_diff(accumulated, combined, gradients=True), 0)
        assert_close(max_diff(accumulated, combined), 0)

    def test_repeated_seed_and_input_produce_identical_results(self):
        runs = []
        for _ in range(2):
            student, teacher = models()
            optimizer = torch.optim.SGD(student.parameters(), lr=LR)
            results = [
                train_step(student, optimizer, [[MIXED], [], [SHORT]],
                           teacher=teacher, pad_token_id=PAD, mode="hybrid", teacher_slot=0)
                for _ in range(3)
            ]
            runs.append((student, results))
        self.assertEqual(runs[0][1], runs[1][1])
        self.assertEqual(max_diff(runs[0][0], runs[1][0]), 0)

    def test_invalid_updates_do_not_run_models_or_step(self):
        student, teacher = models()
        optimizer = torch.optim.SGD(student.parameters(), lr=LR)
        for message, batches, options in (
            ("valid CE target", [[], [TrainingExample([1, 2], ["prompt", "pad"])]], {}),
            ("hybrid mode", [[SHORT], [HUMAN]], {}),
            ("independent", [[SHORT]], {"teacher": student}),
            ("DistributedDataParallel", [[SHORT]], {"historical_group_id": 0}),
        ):
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                train_step(student, optimizer, batches, pad_token_id=PAD, **options)
        self.assertEqual(student.calls, [])
        self.assertEqual(max_diff(student, teacher), 0)

    @unittest.skipUnless(
        os.environ.get("ANKA_TEST_DDP") == "1" and distributed.is_gloo_available(),
        "set ANKA_TEST_DDP=1 on a host with Gloo and local sockets",
    )
    def test_historical_two_gloo_ranks_against_flat_reference(self):
        with tempfile.TemporaryDirectory() as directory:
            rendezvous = (Path(directory) / "gloo").as_uri()
            torch.multiprocessing.spawn(ddp_worker, args=(rendezvous,), nprocs=2, join=True)
