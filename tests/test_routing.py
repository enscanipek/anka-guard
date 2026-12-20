import unittest

from anka_guard import AnkaV3, route_targets


class RoutingTest(unittest.TestCase):
    def test_human_targets_use_ce_only_in_hybrid_mode(self):
        result = route_targets(
            [11, 12, 13], ["prompt", "human", "human"],
            teacher_selected=True, mode="hybrid",
        )
        self.assertEqual(result.labels, (-100, 12, 13))
        self.assertEqual(result.kl_mask, (False, False, False))
        self.assertEqual((result.human_targets, result.synthetic_targets), (2, 0))
        self.assertEqual(result.human_ratio, 1.0)
        self.assertFalse(result.use_teacher)

    def test_synthetic_targets_use_ce_and_kl_in_reference_mode(self):
        result = route_targets([11, 12], ["prompt", "synthetic"], teacher_selected=True)
        self.assertEqual(result.labels, (-100, 12))
        self.assertEqual(result.kl_mask, (False, True))
        self.assertEqual((result.human_targets, result.synthetic_targets), (0, 1))
        self.assertEqual(result.human_ratio, 0.0)
        self.assertTrue(result.use_teacher)

    def test_mixed_sources_in_selected_and_unselected_slots(self):
        for selected in (True, False):
            with self.subTest(selected=selected):
                result = route_targets(
                    [11, 12, 13, 14, 2, 2],
                    ["prompt", "prompt", "human", "synthetic", "synthetic", "pad"],
                    teacher_selected=selected, mode="hybrid",
                )
                self.assertEqual(result.labels, (-100, -100, 13, 14, 2, -100))
                self.assertEqual(result.kl_mask, (False, False, False, selected, selected, False))
                self.assertEqual((result.human_targets, result.synthetic_targets), (1, 2))
                self.assertAlmostEqual(result.human_ratio, 1 / 3)
                self.assertEqual(result.use_teacher, selected)

    def test_padding_preserves_unshifted_target_masks_and_counts(self):
        for mode, first, second in (
            ("reference", "synthetic", "synthetic"),
            ("reference", "human", "synthetic"),
            ("hybrid", "synthetic", "human"),
            ("hybrid", "human", "synthetic"),
        ):
            for selected in (True, False):
                for left, right in ((0, 0), (1, 0), (3, 2), (0, 2)):
                    with self.subTest(mode=mode, sources=(first, second),
                                      selected=selected, left=left, right=right):
                        r = route_targets(
                            [2] * left + [9, 10] + [2] * right,
                            ["pad"] * left + [first, second] + ["pad"] * right,
                            teacher_selected=selected, mode=mode,
                        )
                        use_kl = selected and second == "synthetic"
                        self.assertEqual(r.labels, (-100,) * (left + 1) + (10,) + (-100,) * right)
                        self.assertEqual(r.kl_mask, (False,) * (left + 1) + (use_kl,) + (False,) * right)
                        self.assertEqual(r.use_teacher, use_kl)
                        self.assertEqual(r.human_targets, int(second == "human"))
                        self.assertEqual(r.synthetic_targets, int(second == "synthetic"))

    def test_left_padded_prompt_still_predicts_eos_with_shared_pad_id(self):
        r = route_targets([2, 7, 2, 2], ["pad", "prompt", "synthetic", "pad"], teacher_selected=True)
        self.assertEqual(r.labels, (-100, -100, 2, -100))
        self.assertEqual(r.kl_mask, (False, False, True, False))
        self.assertEqual(r.synthetic_targets, 1)
        with self.assertRaisesRegex(ValueError, "human targets"):
            route_targets([2, 7, 9], ["pad", "prompt", "human"], teacher_selected=True)

    def test_no_target_directly_after_padding(self):
        for sources in (["pad", "pad"], ["pad", "synthetic"], ["prompt", "pad", "synthetic"]):
            with self.subTest(sources=sources):
                r = route_targets([2] * len(sources), sources, teacher_selected=True)
                self.assertEqual(r.labels, (-100,) * len(sources))
                self.assertEqual(r.kl_mask, (False,) * len(sources))
                self.assertEqual((r.human_targets, r.synthetic_targets), (0, 0))
                self.assertFalse(r.use_teacher)

    def test_first_position_cannot_be_a_target(self):
        for source in ("human", "synthetic"):
            with self.subTest(source=source):
                result = route_targets([11, 12], [source, "synthetic"], teacher_selected=True)
                self.assertEqual(result.labels, (-100, 12))
                self.assertEqual(result.kl_mask, (False, True))
                self.assertEqual((result.human_targets, result.synthetic_targets), (0, 1))

    def test_empty_local_slot_is_distinct_from_empty_update(self):
        for tokens, sources in (([], []), ([11, 2], ["prompt", "pad"])):
            with self.subTest(tokens=tokens):
                result = route_targets(tokens, sources, teacher_selected=True)
                self.assertEqual(result.labels, (-100,) * len(tokens))
                self.assertEqual(result.kl_mask, (False,) * len(tokens))
                self.assertEqual((result.human_targets, result.synthetic_targets), (0, 0))
                self.assertIsNone(result.human_ratio)
                self.assertFalse(result.use_teacher)

        recipe = AnkaV3()
        plan = recipe.plan(group_id=0, micro=2, rank=0, local_targets=0, global_targets=1)
        self.assertFalse(plan.use_teacher)
        with self.assertRaisesRegex(ValueError, "global_targets must be positive"):
            recipe.plan(group_id=0, micro=2, rank=0, local_targets=0, global_targets=0)

    def test_eos_and_padding_with_same_id_use_source_tags(self):
        result = route_targets(
            [11, 2, 2], ["prompt", "synthetic", "pad"], teacher_selected=True,
        )
        self.assertEqual(result.labels, (-100, 2, -100))
        self.assertEqual(result.kl_mask, (False, True, False))
        self.assertEqual(result.synthetic_targets, 1)

    def test_unknown_and_evaluation_sources_are_rejected(self):
        for source in ("unknown", "eval", "H_eval", None):
            with self.subTest(source=source):
                with self.assertRaisesRegex(ValueError, "unknown source at position 0"):
                    route_targets([11], [source], teacher_selected=False)

    def test_rejects_mismatched_lengths(self):
        for tokens, sources in (([11], []), ([], ["prompt"])):
            with self.subTest(tokens=tokens, sources=sources):
                with self.assertRaisesRegex(ValueError, "same length"):
                    route_targets(tokens, sources, teacher_selected=False)

    def test_reference_mode_rejects_human_targets(self):
        with self.assertRaisesRegex(ValueError, "human targets require explicit hybrid mode"):
            route_targets([11, 12], ["prompt", "human"], teacher_selected=False)

    def test_single_position_sequence_has_no_targets(self):
        for source in ("prompt", "human", "synthetic", "pad"):
            with self.subTest(source=source):
                result = route_targets([11], [source], teacher_selected=True)
                self.assertEqual(result.labels, (-100,))
                self.assertEqual(result.kl_mask, (False,))
                self.assertEqual((result.human_targets, result.synthetic_targets), (0, 0))
                self.assertIsNone(result.human_ratio)
                self.assertFalse(result.use_teacher)

    def test_rejects_invalid_token_ids(self):
        for token in (-100, True, 1.0, "11"):
            with self.subTest(token=token):
                with self.assertRaisesRegex(ValueError, "non-negative integer"):
                    route_targets([token], ["prompt"], teacher_selected=False)

    def test_rejects_invalid_container_and_options(self):
        with self.assertRaisesRegex(ValueError, "tokens must be a sequence"):
            route_targets(b"\x0b", ["prompt"], teacher_selected=False)
        with self.assertRaisesRegex(ValueError, "sources must be a sequence"):
            route_targets([11], "prompt", teacher_selected=False)
        with self.assertRaisesRegex(ValueError, "teacher_selected must be a bool"):
            route_targets([], [], teacher_selected=1)
        with self.assertRaisesRegex(ValueError, "mode must be"):
            route_targets([], [], teacher_selected=False, mode="mixed")
