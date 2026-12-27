import unittest

from speed_cost import components, summarize, extra_cost, per_metre, completed


class SpeedCostTests(unittest.TestCase):
    def test_command(self):
        self.assertEqual(extra_cost(1,0), 0)
        for c in (.45,.50,.55):
            self.assertEqual(extra_cost(c,c), 0)
            self.assertEqual(extra_cost(c-.1,c), 0)
            self.assertLess(per_metre(c+.09,c), per_metre(c,c))
            for i in range(1,101):
                self.assertGreaterEqual(per_metre(i/100,c,True),per_metre(c,c,True)-1.e-12)

    def test_signed_decomposition_and_bounds(self):
        v = [.32,.64,.48,.62]
        c = [.45,.45,.55,.55]
        t = components(dict(decisions=4,mean_cmd_m_s=sum(c)/4,mean_vx_m_s=sum(v)/4,
                            mae_m_s=sum(abs(x-y) for x,y in zip(v,c))/4))
        r = summarize(t,1)
        self.assertAlmostEqual(r['positive_mean'],(.19+.07)/4)
        self.assertAlmostEqual(r['shortfall_mean'],(.13+.07)/4)
        low,high = r['extra_cost_per_lane']
        actual = sum(extra_cost(x,y) for x,y in zip(v,c))
        self.assertLess(low,actual)
        self.assertLess(actual,high)

    def test_swinging_at_the_right_average(self):
        row = dict(outcome='complete',speed=.5,flat_ticks=2,arrive=1.,vflat=1.,vmae=.2)
        r = completed([row])
        self.assertAlmostEqual(r['extra_cost'], .0008)
        self.assertEqual(r['cost_from_trial_mean'], 0)
