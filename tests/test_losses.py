import unittest

try:
    import torch
except ModuleNotFoundError as error:
    if error.name != "torch":
        raise
    raise unittest.SkipTest("PyTorch is required for the optional loss tests") from error

from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from anka_guard import AnkaV3, route_targets
from anka_guard.losses import anka_loss, causal_ce_sum, count_targets, forward_kl_sum


# The small fixtures use order-one float32 logits. Allow eight float32 epsilons
# for the different reduction orders and for the independent float64 oracle.
FLOAT32_TOL = 8 * torch.finfo(torch.float32).eps


def m10_kl(student, teacher, labels):
    """M10_REFERANS.md calculation, with teacher detached by the caller."""
    rows, times = torch.where(labels[:, 1:] != -100)
    teacher_rows = rows.to(teacher.device)
    teacher_times = times.to(teacher.device)

    def piece(s, t, r, pos):
        log_q = t.to(s.device, dtype=torch.float32).log_softmax(-1)
        log_p = s[r, pos].float().log_softmax(-1)
        return (log_q.exp() * (log_q - log_p)).sum()

    total = student.new_zeros((), dtype=torch.float32)
    for start in range(0, len(rows), 16):
        chunk = slice(start, start + 16)
        total = total + checkpoint(
            piece, student, teacher[teacher_rows[chunk], teacher_times[chunk]],
            rows[chunk], times[chunk], use_reentrant=False, preserve_rng_state=False,
        )
    return total


def fixture_logits(size):
    values = torch.arange(size * 4, dtype=torch.float32).reshape(1, size, 4)
    return (values * 0.31).sin(), (values * 0.57).cos()


class LossTest(unittest.TestCase):
    def assert_close(self, actual, expected):
        torch.testing.assert_close(actual, expected, atol=FLOAT32_TOL, rtol=FLOAT32_TOL)

    def test_m10_kl_value_and_student_gradient_across_chunks(self):
        student, teacher = (logits.reshape(2, 12, 4) for logits in fixture_logits(24))
        student.requires_grad_()
        teacher.requires_grad_()
        labels = torch.arange(24).remainder(4).reshape(2, 12)
        labels[:, :2] = -100
        labels[:, -1] = -100
        mask = labels != -100
        actual = forward_kl_sum(student, teacher, labels, mask)
        expected = m10_kl(student, teacher.detach(), labels)
        expected_grad, = torch.autograd.grad(expected, student)
        actual.backward()
        self.assert_close(actual, expected)
        self.assert_close(student.grad, expected_grad)
        self.assertIsNone(teacher.grad)
        self.assertGreater(student.grad.abs().max().item(), 0)
        print(
            f"\nM10 KL max abs: loss={(actual - expected).abs().item():.9g}, "
            f"gradient={(student.grad - expected_grad).abs().max().item():.9g}"
        )

    def test_independent_pytorch_kl_oracle_and_direction(self):
        student = torch.tensor([[[0.0, 1.0, -2.0], [0.0, 0.0, 0.0]]], dtype=torch.float64)
        teacher = torch.tensor([[[2.0, 0.0, -0.5], [0.0, 0.0, 0.0]]], dtype=torch.float64)
        labels = torch.tensor([[-100, 0]])
        actual = forward_kl_sum(student, teacher, labels, labels != -100)
        log_p = student[:, 0].log_softmax(-1)
        log_q = teacher[:, 0].log_softmax(-1)
        forward = F.kl_div(log_p, log_q, log_target=True, reduction="sum")
        reverse = F.kl_div(log_q, log_p, log_target=True, reduction="sum")
        self.assertEqual(actual.dtype, torch.float32)
        self.assert_close(actual, forward.float())
        self.assertGreater((actual - reverse).abs().item(), 0.1)

    def test_identical_distributions(self):
        student, _ = fixture_logits(3)
        labels = torch.tensor([[-100, 1, 2]])
        teacher = student + 2.0
        self.assert_close(forward_kl_sum(student, teacher, labels, labels != -100), torch.tensor(0.0))

    def test_prompt_padding_eos_and_single_shift(self):
        routing = route_targets(
            [3, 1, 0, 2, 2], ["prompt", "prompt", "synthetic", "synthetic", "pad"],
            teacher_selected=True,
        )
        labels = torch.tensor([routing.labels])
        mask = torch.tensor([routing.kl_mask])
        student, teacher = fixture_logits(5)
        student.requires_grad_()
        # Even a nonignored label and a true mask at position zero are excluded.
        labels[0, 0] = 3
        mask[0, 0] = True
        self.assertEqual(count_targets(labels, mask), (2, 2))
        log_probs = student.log_softmax(-1)
        expected = -log_probs[0, 1, 0] - log_probs[0, 2, 2]
        actual = causal_ce_sum(student, labels)
        self.assert_close(actual, expected)
        kl = forward_kl_sum(student, teacher, labels, torch.ones_like(mask))
        self.assert_close(kl, m10_kl(student, teacher, labels))
        actual.backward()
        self.assertEqual(student.grad[0, [0, 3, 4]].count_nonzero().item(), 0)
        self.assertTrue(torch.all(student.grad[0, [1, 2]].abs().sum(-1) > 0).item())

    def test_hybrid_gradients_are_source_specific(self):
        student, teacher = fixture_logits(5)
        student.requires_grad_()
        teacher.requires_grad_()
        tokens = [3, 1, 0, 2, 2]
        sources = ["prompt", "human", "synthetic", "synthetic", "pad"]
        for selected in (True, False):
            with self.subTest(selected=selected):
                routing = route_targets(tokens, sources, teacher_selected=selected, mode="hybrid")
                labels = torch.tensor([routing.labels])
                mask = torch.tensor([routing.kl_mask])
                self.assertEqual(count_targets(labels, mask), (3, 2 if selected else 0))
                ce = causal_ce_sum(student, labels)
                kl = forward_kl_sum(student, teacher if routing.use_teacher else None, labels, mask)
                kl_grad, teacher_grad = torch.autograd.grad(
                    kl, (student, teacher), allow_unused=True,
                )
                ce_grad, = torch.autograd.grad(ce, student)
                self.assertIsNone(teacher_grad)
                self.assertGreater(ce_grad[0, 0].abs().sum().item(), 0)
                self.assertEqual(kl_grad[0, [0, 3, 4]].count_nonzero().item(), 0)
                if selected:
                    self.assertTrue(torch.all(kl_grad[0, [1, 2]].abs().sum(-1) > 0).item())
                else:
                    self.assertEqual(kl.item(), 0)
                    self.assertEqual(kl_grad.count_nonzero().item(), 0)
                    self.assert_close(anka_loss(ce, kl, global_targets=3), ce / 3)

    def test_empty_local_slots_have_finite_zero_loss_and_gradient(self):
        for shape in ((0, 4, 4), (2, 0, 4), (1, 1, 4), (1, 4, 4)):
            with self.subTest(shape=shape):
                student = torch.full(shape, float("nan"), requires_grad=True)
                labels = torch.full(shape[:2], -100, dtype=torch.long)
                mask = torch.zeros_like(labels, dtype=torch.bool)
                self.assertEqual(count_targets(labels, mask), (0, 0))
                ce = causal_ce_sum(student, labels)
                kl = forward_kl_sum(student, None, labels, mask)
                loss = anka_loss(ce, kl, global_targets=5)
                self.assertEqual(loss.item(), 0)
                loss.backward()
                torch.testing.assert_close(student.grad, torch.zeros_like(student), atol=0, rtol=0)

    def test_loss_rejects_empty_global_update(self):
        zero = torch.tensor(0.0)
        with self.assertRaisesRegex(ValueError, "global_targets must be a positive"):
            anka_loss(zero, zero, global_targets=0)

    def test_invalid_logits_and_masks(self):
        student, teacher = fixture_logits(3)
        labels = torch.tensor([[-100, 1, 2]])
        mask = labels != -100
        for bad_teacher in (teacher[:, :-1], teacher[..., :-1], teacher.long()):
            with self.subTest(shape=bad_teacher.shape, dtype=bad_teacher.dtype):
                with self.assertRaisesRegex(ValueError, "teacher logits"):
                    forward_kl_sum(student, bad_teacher, labels, mask)
        with self.assertRaisesRegex(ValueError, "teacher logits are required"):
            forward_kl_sum(student, None, labels, mask)
        with self.assertRaisesRegex(ValueError, "kl_mask"):
            count_targets(labels, mask.long())
        with self.assertRaisesRegex(ValueError, "student logits"):
            causal_ce_sum(student, labels[:, :-1])

    def test_single_device_normalizes_uneven_microsteps_by_global_count(self):
        student, teacher = fixture_logits(5)
        labels = torch.tensor([[-100, 2, 1, 0, 3], [-100, 3, -100, -100, -100]])
        students = torch.cat((student, student.flip(-1)))
        teachers = torch.cat((teacher, teacher.flip(-1)))
        total = count_targets(labels).ce
        partial = sum(
            anka_loss(
                causal_ce_sum(s, y), forward_kl_sum(s, t, y, y != -100), global_targets=total,
            )
            for s, t, y in zip(students.split(1), teachers.split(1), labels.split(1))
        )
        expected_ce = F.cross_entropy(students[:, :-1].transpose(1, 2), labels[:, 1:])
        expected = expected_ce + 0.25 * m10_kl(students, teachers, labels) / total
        self.assertEqual(total, 5)
        self.assert_close(partial, expected)

    def test_two_ranks_four_micros_and_one_optimizer_step(self):
        recipe = AnkaV3()
        max_loss_diff = max_grad_diff = max_update_diff = 0.0

        for counts in ((2, 1, 0, 3, 4, 2, 0, 1), (2, 1, 0, 3, 0, 2, 0, 1)):
            with self.subTest(counts=counts):
                group = 0
                selected_slot = recipe.teacher_slot(group)
                initial = torch.tensor([0.2, -0.3, 0.1, 0.4])
                ranks = [initial.clone().requires_grad_() for _ in range(recipe.world_size)]
                reference = initial.clone().requires_grad_()
                base, teacher = fixture_logits(5)
                labels = torch.tensor([
                    [-100] + [i % 4 for i in range(n)] + [-100] * (4 - n)
                    for n in counts
                ])
                total = count_targets(labels).ce
                rank_values = []
                for slot, (y, n) in enumerate(zip(labels.split(1), counts)):
                    micro, rank = divmod(slot, recipe.world_size)
                    s = base * (1 + slot / 8) + ranks[rank]
                    plan = recipe.plan(
                        group_id=group, micro=micro, rank=rank,
                        local_targets=n, global_targets=total,
                    )
                    routing = route_targets(
                        [0, *range(4)], ["prompt"] + ["synthetic"] * n + ["pad"] * (4 - n),
                        teacher_selected=slot == selected_slot,
                    )
                    torch.testing.assert_close(torch.tensor([routing.labels]), y, atol=0, rtol=0)
                    mask = torch.tensor([routing.kl_mask])
                    self.assertEqual(plan.use_teacher, routing.use_teacher)
                    actual = anka_loss(
                        causal_ce_sum(s, y),
                        forward_kl_sum(s, teacher if plan.use_teacher else None, y, mask),
                        global_targets=total, gradient_average_size=recipe.world_size,
                        teacher_inclusion_probability=1 / recipe.slots,
                    )
                    if n:
                        ce_mean = F.cross_entropy(s[:, :-1].transpose(1, 2), y[:, 1:])
                    else:
                        ce_mean = s[:, :0].sum()
                    expected_local = ce_mean * plan.ce_mean_weight
                    if plan.use_teacher:
                        expected_local = expected_local + m10_kl(s, teacher, y) * plan.forward_kl_sum_weight
                    self.assert_close(actual, expected_local)
                    max_loss_diff = max(max_loss_diff, (actual - expected_local).abs().item())
                    rank_values.append(actual.detach())
                    actual.backward()

                # The flattened reference processes all targets with one CE mean.
                # Only the historical selected slot contributes the scaled KL.
                combined = torch.cat([
                    base * (1 + slot / 8) + reference for slot in range(recipe.slots)
                ])
                expected = F.cross_entropy(combined[:, :-1].transpose(1, 2), labels[:, 1:])
                selected = slice(selected_slot, selected_slot + 1)
                expected = expected + 8 * 0.25 / total * m10_kl(
                    combined[selected], teacher, labels[selected],
                )
                actual = sum(rank_values) / recipe.world_size
                self.assert_close(actual, expected)
                max_loss_diff = max(max_loss_diff, (actual - expected).abs().item())

                expected.backward()
                average_grad = torch.stack([rank.grad for rank in ranks]).mean(0)
                self.assert_close(average_grad, reference.grad)
                max_grad_diff = max(max_grad_diff, (average_grad - reference.grad).abs().max().item())

                for rank in ranks:
                    rank.grad = average_grad.clone()
                    torch.optim.SGD([rank], lr=recipe.peak_lr).step()
                torch.optim.SGD([reference], lr=recipe.peak_lr).step()
                for rank in ranks:
                    # At this fixture's parameter scale, require at most one
                    # float32 rounding unit near 0.5 after the SGD update.
                    torch.testing.assert_close(rank, reference, atol=2**-25, rtol=0)
                    self.assertGreater((rank - initial).abs().max().item(), 0)
                    max_update_diff = max(max_update_diff, (rank - reference).abs().max().item())

        print(
            f"\nDDP simulation max abs: loss={max_loss_diff:.9g}, "
            f"gradient={max_grad_diff:.9g}, SGD parameter={max_update_diff:.9g}"
        )
