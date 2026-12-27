"""Avoid synthetic-policy double counting and control changes in trial pairing."""
import unittest
from interval_change import pool
from module_effects import compare


def row(n, passes):
    return dict(episodes=n, pass_rates=[passes / n] * 10, arrivals=passes,
                completions=passes, failures={'course_exit': n - passes})


class Changes(unittest.TestCase):
    def test_pool_uses_terminal_counts(self):
        result = pool([row(9, 5), row(1, 0)])
        self.assertEqual(result['episodes'], 10)
        self.assertEqual(result['pass_counts'], [5] * 10)
        self.assertEqual(result['losses'], [5] + [0] * 11)
        self.assertEqual(result['conditional_pct'], [50] + [100] * 11)
        self.assertEqual(result['of_all_pct'], [50] * 12)

    def test_pool_requires_actual_sequential_support_counts(self):
        for rate in [.41, 1.]:
            r = row(9, 4)
            r['pass_rates'][3] = rate
            with self.assertRaises(ValueError):
                pool([r])

    def test_pairs_condition_on_each_component(self):
        def test_panel(first):
            return {(di, i, .52): {'safe': first <= i < first+20}
                    for i in range(100) for di in ('UP', 'DOWN')}
        p = [test_panel(n) for n in (1, 2, 6, 10)]
        result = compare(p)['DOWN']['safe']
        self.assertEqual(result['counts'], [20]*4)
        self.assertEqual(result['encoder_given_old_actor'], {'lost': 1, 'gained': 1})
        self.assertEqual(result['actor_given_new_encoder'], {'lost': 8, 'gained': 8})
        self.assertEqual(result['both'], {'lost': 9, 'gained': 9})
        p[2][('UP', 7, .51)] = p[2].pop(('UP', 7, .52))
        with self.assertRaises(ValueError):
            compare(p)


if __name__ == '__main__':
    unittest.main()
