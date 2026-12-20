"""Guard snapshot compatibility across release boundaries."""

import unittest
from pathlib import Path

from anka_guard import AnkaGuard


def dev6_state():
    # Historical shape is fixed here so a future serializer cannot rewrite the test.
    return {
        "state_version": 2, "package_version": "0.1.0.dev6",
        "sampler": "uniform-without-replacement-v1",
        "config": {"mode": "reference", "seed": 2204, "kl_weight": 0.25,
                   "teacher_sampling": 0.125, "lr_multiplier": 0.5,
                   "pad_token_id": 2, "preset": "anka-v3"},
        "next_group_id": 1, "successful_updates": 1,
    }


class ReleaseCompatibilityTest(unittest.TestCase):
    def test_dev6_resume_keeps_teacher_sequence(self):
        guard = AnkaGuard.from_preset("anka-v3", pad_token_id=2)
        state = dev6_state()
        guard.load_state_dict(state)
        self.assertEqual(guard.select_teacher_slots(8), (0,))
        self.assertEqual(guard.state_dict(), {**state, "package_version": "0.1.1"})
        self.assertEqual(state["package_version"], "0.1.0.dev6")

    def test_010_resume_keeps_next_group_and_slot(self):
        # Captured after one successful update with the published 0.1.0 wheel.
        state = {
            "state_version": 2, "package_version": "0.1.0",
            "sampler": "uniform-without-replacement-v1",
            "config": {"mode": "reference", "seed": 2204, "kl_weight": 0.25,
                       "teacher_sampling": 0.125, "lr_multiplier": 0.5,
                       "pad_token_id": 2, "preset": "anka-v3"},
            "next_group_id": 1, "successful_updates": 1,
        }
        guard = AnkaGuard.from_preset("anka-v3", pad_token_id=2)
        guard.load_state_dict(state)
        self.assertEqual(guard.next_group_id, 1)
        self.assertEqual(guard.select_teacher_slots(8), (0,))
        self.assertEqual(guard.state_dict(), {**state, "package_version": "0.1.1"})
        self.assertEqual(state["package_version"], "0.1.0")

    def test_dev6_mismatch_is_still_rejected(self):
        guard = AnkaGuard.from_preset("anka-v3", pad_token_id=2)
        state = dev6_state()
        state["config"]["lr_multiplier"] = 1.0
        with self.assertRaisesRegex(ValueError, "config"):
            guard.load_state_dict(state)
        self.assertEqual(guard.next_group_id, 0)

    def test_version_matches_distribution_metadata(self):
        version = AnkaGuard().state_dict()["package_version"]
        pyproject = Path(__file__).resolve().parents[1] / "pyproject.toml"
        self.assertIn(f'version = "{version}"', pyproject.read_text(encoding="utf-8").splitlines())
