import unittest
from rollout_drift import drift


def window():
    return [dict(update=i, anchor_hash='fixed', anchor_raw_action_rmse_before=.12+.0003*i,
                 anchor_raw_action_rmse_after=.1201+.0003*i, min_action_std=.05,
                 max_action_std=.1, mean_shift_kl=.002, mean_std_after=.08,
                 post_update_exact_kl=.0021, anchor_kl=80., official_anchor_coef=.005)
            for i in range(1,51)]


class Movement(unittest.TestCase):
    def test_before_after_and_join(self):
        r=drift(window())
        self.assertAlmostEqual(r['same_inputs'], .005)
        self.assertAlmostEqual(r['between_rollouts'], .0098)
        self.assertAlmostEqual(r['total'], .0148)
        self.assertEqual(r['farther'],50)

    def test_reference_and_kl(self):
        for key,val in [('anchor_hash','changed'), ('update',17), ('mean_shift_kl',0.)]:
            rows=window()
            rows[2][key]=val
            with self.assertRaises(ValueError):
                drift(rows)
