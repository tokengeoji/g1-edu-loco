import unittest
import numpy as np
import startup_input as si


class StartupTest(unittest.TestCase):
    @staticmethod
    def panel():
        idx=np.arange(5880)
        selected=idx[(idx//14)%5==idx%14%5]
        slots=np.tile(selected%14,4)
        times=np.tile(selected//14,4)+np.repeat([0,420,0,420],len(selected))
        age=4*(times%400)
        return slots,age

    def test_boundaries_and_lanes(self):
        slot,age=self.panel()
        group=si.group_start(slot,age)
        self.assertEqual(len(np.unique(group)),28*3)
        first=np.unique(group)[0]
        self.assertEqual((group==first).sum(),80)
        slot[4]+=1
        with self.assertRaises(AssertionError):
            si.group_start(slot,age)

    def test_no_walking_frame_leak(self):
        slot,age=self.panel()
        frames=age.astype(float)
        move=age>=200
        memory=np.full_like(frames,.7)
        result,samples=si.startup(frames,memory,slot,age,move)
        self.assertEqual(len(samples),56)
        np.testing.assert_array_equal(memory[~move],result[~move])
        self.assertTrue(np.all(result[move]>=120))
        frames[move]=9999.
        other,_=si.startup(frames,memory,slot,age,move)
        np.testing.assert_array_equal(result,other)

    def test_first_exposure_delivered_twice(self):
        slots=np.tile(np.arange(14),1680)
        step=np.repeat(np.arange(1680)%420,14)
        age=4*step
        move=step>=50
        depth=np.maximum(0.,step-1.)*.01
        memory=np.zeros_like(depth)
        d=dict(slot=slots,age=age,depth=depth,memory=memory,command=move*.5,
               imu=np.zeros((len(step),3)))
        mask=np.flatnonzero((step%5)==(slots%5))
        new,report=si.consecutive(d,mask,memory[mask],move[mask])
        self.assertEqual(report['median5']['up']['episodes'],28)
        np.testing.assert_allclose(new['median5'].numpy()[move[mask]],.02)
        np.testing.assert_allclose(new['second'].numpy()[move[mask]],.01)
        np.testing.assert_allclose(new['last20'].numpy()[move[mask]],.385)
        d['depth'][14]=12.
        with self.assertRaises(AssertionError):
            si.consecutive(d,mask,memory[mask],move[mask])

    def test_no_episode_crossing_between_seeds(self):
        age=np.repeat(np.arange(1680)%840,14)*4
        self.assertEqual(len(np.unique(si.state_groups(age))),28)
        age[840*14]=4
        with self.assertRaises(AssertionError):
            si.state_groups(age)
