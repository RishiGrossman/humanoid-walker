import unittest
import numpy as np
from walking import arm_qualities, paired_bonus, speed_bonus
from environment import make_single_env

class RewardTests(unittest.TestCase):
    def test_speed_and_safety(self):
        self.assertGreater(speed_bonus(2,1,1),speed_bonus(1,1,1))
        self.assertEqual(speed_bonus(3,1,1),speed_bonus(9,1,1))
        self.assertEqual(speed_bonus(2,1,1,False),0)
        self.assertEqual(speed_bonus(-1,0,1),0)
        self.assertGreater(speed_bonus(2,1,1),speed_bonus(2,1,0))

    def test_symmetric_opposite_pair(self):
        s,p=arm_qualities(0,[-.1,.1],[-.35,.35],[True,True])
        np.testing.assert_equal(s,[1,1]);np.testing.assert_equal(p,[1,1])
        s2,p2=arm_qualities(1,[.1,-.1],[.35,-.35],[True,True])
        np.testing.assert_equal(s,s2);np.testing.assert_equal(p,p2)
        self.assertEqual(paired_bonus(3,10,s,p),8)
        self.assertEqual(paired_bonus(0,0,s,p),0)
        self.assertGreater(paired_bonus(3,10,s,p),paired_bonus(3,10,[1,0],[1,0]))

    def test_one_bad_arm_does_not_zero_other(self):
        s,p=arm_qualities(0,[-.1,.1],[-.35,.35],[True,False])
        np.testing.assert_equal(s,[1,0]);np.testing.assert_equal(p,[1,0])
        s,p=arm_qualities(0,[-.1,.1],[-3,.35],[True,True])
        np.testing.assert_equal(s,[0,1])

    def test_physics_finite(self):
        e=make_single_env();e.reset(seed=5)
        try:
            for _ in range(300):
                obs,reward,done,tr,info=e.step(e.action_space.sample())
                self.assertTrue(np.isfinite(obs).all() and np.isfinite(reward))
                if done or tr:e.reset()
        finally:e.close()

if __name__=='__main__':unittest.main()
