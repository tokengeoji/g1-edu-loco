"""Avoid synthetic-policy double counting and control changes in trial pairing."""
import unittest
from interval_change import pool
from module_effects import compare


def row(n, passes):
    return dict(episodes=n, pass_rates=[passes / n] * 10, arrivals=passes,
                completions=passes, failures={'course_exit': n - passes})


class Changes(unittest.TestCase):
    def test_exit_bounds_use_the_known_non_completers(self):
        from course_exit import overlap, terminal_bounds
        self.assertEqual(overlap(8, 6, 5), [3, 5])
        # First row has exits only after a full sequence. Only the second
        # row has a partial sequence. Combining counts first would lose that.
        a, b = row(6, 6), row(6, 1)
        a.update(completions=1, failures=dict(course_exit=5))
        b.update(failures=dict(course_exit=2, fall=3))
        for record in a, b:
            record['reach_rates'] = [1.]*10
        counts = terminal_bounds([a, b])
        self.assertEqual(counts['exit_overlap_bounds']['before_ten'], [2, 2])
        self.assertEqual(counts['exit_overlap_bounds']['after_ten'], [5, 5])
        self.assertEqual(counts['loaded_without_sequence'][-1], 5)
        a['reach_rates'][3] = 0.
        with self.assertRaises(ValueError):
            terminal_bounds([a, b])

    def test_exit_by_foot_or_floor(self):
        from course_exit import classify
        import numpy as np
        pose = np.zeros((3,14))
        case = dict(pose=pose, contacts=np.empty((0,9)),
                    body_names=['left_ankle_roll_link','right_ankle_roll_link'],
                    geom_names=['iic_floor_col'])
        trial = dict(n=10,go=.29,steps=3)
        pose[-1,7] = 6.41
        self.assertEqual(classify(case, trial), 'front')
        pose[-1,7], pose[-1,5] = 6., -.65
        self.assertEqual(classify(case, trial), 'side')
        case['contacts'] = np.array([[3,1,0,1,0,0,0,0,0]])
        self.assertEqual(classify(case, trial), 'side+floor')
        pose[1,1] = .7
        with self.assertRaises(ValueError):
            classify(case, trial)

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
