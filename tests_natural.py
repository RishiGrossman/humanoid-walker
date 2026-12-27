import unittest
import numpy as np
from walking import pace_reward, quality_cost
from environment import make_single_env

class NaturalTests(unittest.TestCase):
    def test_pace_rewards_walking_not_standing_or_sprinting(self):
        self.assertEqual(pace_reward(0),0)
        self.assertGreater(pace_reward(1.2),pace_reward(.1))
        self.assertGreater(pace_reward(1.2),pace_reward(3))
        self.assertLess(pace_reward(-1),0)

    def test_costs_are_soft_bounded_and_direction_symmetric(self):
        self.assertEqual(quality_cost(5,.1,.2,0,False),0)
        self.assertGreater(quality_cost(30,1,3,1,True),0)
        self.assertLessEqual(quality_cost(180,100,100,100,True),1.3)
        self.assertEqual(quality_cost(20,.4,1,.1,False),quality_cost(20,-.4,1,.1,False))

    def test_simulation_is_finite(self):
        e=make_single_env();e.reset(seed=7)
        try:
            for _ in range(400):
                o,r,t,tr,i=e.step(e.action_space.sample())
                self.assertEqual(o.shape,(359,))
                self.assertTrue(np.isfinite(o).all() and np.isfinite(r))
                self.assertGreaterEqual(i['gait_quality_cost'],0)
                if i.get('motion_guard'):self.assertEqual(r,-10)
                if t or tr:e.reset()
        finally:e.close()

if __name__=='__main__':unittest.main()
