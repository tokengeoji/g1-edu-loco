import unittest
from episode_rewards import account


def example(u, begin, new_steps, arrivals):
    # Two terminated episodes per direction. One completes, one falls after one step.
    direction = dict(episodes=2, completions=1, arrivals=1, failures=dict(fall=1, deadline=0),
                     pass_rates=[1., .5], edge_violations=1, tread_supports=8, transitions=60480)
    pay = dict(step=1.5*new_steps, destination=4.*arrivals, standing=0., failure=-20.,
               flat_walk=3., flat_timeout=0., unfinished=0., edge_penetration=-.16)
    return dict(update=u, start_tick=begin, end_tick=begin+1680, lanes=288, courses=dict(steps=2),
                directions=dict(up=direction, down=direction.copy()), reward_sums=pay,
                reward_per_lane_window=sum(pay.values())/288)


class Rewards(unittest.TestCase):
    def test_nonzero_carry_and_reset(self):
        first, second = account([example(50, 0, 9, 3), example(51, 1680, 5, 1),
                                 example(52, 0, 6, 2)], 2)
        self.assertEqual(first['paid']-first['closed'], 8.5)
        self.assertEqual(second['opening'], 8.5)
        self.assertEqual(second['reset_subtotal'], 3.)
        self.assertEqual(second['paid']-second['closed'], -5.5)
        self.assertEqual(second['directions']['down']['mean_task_failed'], -8.5)
        self.assertEqual(second['directions']['down']['edge_pct'], 12.5)

    def test_reject_missing_reset_and_impossible_load(self):
        for rows in ([example(50, 1680, 6, 2)], [example(50, 0, 5, 2)],
                     [example(50, 0, 7, 3)], [example(49, 0, 6, 2), example(51, 1680, 6, 2)]):
            with self.assertRaises(ValueError):
                account(rows, 2)

    def test_reject_impossible_counts(self):
        for pair in ([.5, 1.], [1., .75]):
            row = example(50, 0, 6, 2)
            row['directions']['up']['pass_rates'] = pair
            with self.assertRaises(ValueError):
                account([row], 2)

    def test_zero_success_and_all_success(self):
        row = example(50, 0, 6, 2)
        row['directions']['up'].update(completions=2, arrivals=2, failures=dict(deadline=0), pass_rates=[1., 1.])
        row['directions']['down'].update(completions=0, arrivals=0, failures=dict(deadline=0, course_exit=2),
                                      pass_rates=[1., 0.])
        result = account([row], 2)[0]['directions']
        self.assertIsNone(result['up']['mean_task_failed'])
        self.assertEqual(result['down']['mean_task_failed'], -8.5)
        self.assertEqual(result['down']['exits'], 2)
