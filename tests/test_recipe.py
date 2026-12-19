import unittest
from dataclasses import FrozenInstanceError
from anka_guard import AnkaV3


class ReferenceTest(unittest.TestCase):
    def setUp(self):
        self.r = AnkaV3()

    def test_locked_profile(self):
        self.assertEqual((self.r.peak_lr, self.r.kl_weight, self.r.temperature),
                         (1e-5, 0.25, 1.0))
        with self.assertRaises(FrozenInstanceError):
            self.r.kl_weight = 0.0

    def test_m10_reference_slots(self):
        self.assertEqual([self.r.teacher_slot(i) for i in range(16)],
                         [4, 0, 5, 4, 0, 3, 2, 2, 0, 4, 0, 7, 1, 1, 4, 7])

    def test_resume(self):
        for i in (0, 89, 24598):
            self.assertEqual(AnkaV3().teacher_slot(i), self.r.teacher_slot(i))

    def plans(self, group, counts):
        return [self.r.plan(group_id=group, micro=i//2, rank=i%2,
                            local_targets=n, global_targets=sum(counts))
                for i, n in enumerate(counts)]

    def test_global_token_weighting(self):
        counts = [3, 2, 8, 1, 6, 7, 5, 4]
        plans = self.plans(0, counts)
        self.assertEqual([i for i,p in enumerate(plans) if p.use_teacher], [4])
        ce = sum((i+1)*p.ce_mean_weight for i,p in enumerate(plans))/2
        kl = sum(3.5*p.forward_kl_sum_weight for p in plans)/2
        self.assertAlmostEqual(ce, sum((i+1)*n for i,n in enumerate(counts))/sum(counts))
        self.assertAlmostEqual(kl, 8*0.25*3.5/sum(counts))

    def test_empty_selected_slot_is_not_resampled(self):
        plans = self.plans(0, [3, 7, 1, 0, 0, 0, 0, 0])
        self.assertFalse(any(p.use_teacher for p in plans))
        self.assertEqual(sum(p.forward_kl_sum_weight for p in plans), 0)
        self.assertAlmostEqual(sum(p.ce_mean_weight for p in plans)/2, 1.0)

    def test_reject_bad_inputs(self):
        for key,value in (("rank",2), ("micro",4), ("group_id",-1),
                          ("local_targets",5), ("global_targets",0), ("micro",True)):
            args = dict(group_id=0, rank=0, micro=0, local_targets=2, global_targets=4)
            args[key] = value
            with self.assertRaises(ValueError):
                self.r.plan(**args)


if __name__ == "__main__":
    unittest.main()
