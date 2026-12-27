"""Regression checks for alternating-foot rewards and loopholes."""
import unittest
import numpy as np
from environment import make_single_env

class GaitTests(unittest.TestCase):
    def setUp(self):
        self.env = make_single_env()
        self.env.reset(seed=1)
        self.env.next_foot = 0
        self.env.landing_x[:] = 0
        self.env.previous_contact[:] = True

    def tearDown(self):
        self.env.close()

    def move(self, foot, x, speed=.5, airborne_other=False):
        contact = np.array([True, True]);contact[foot] = False
        if airborne_other: contact[:] = False
        for _ in range(6):
            self.env.gait_update(contact, np.array(x), .015, speed, False)
        return self.env.gait_update(np.array([True,True]), np.array(x), .015, speed, False)

    def test_alternation_required(self):
        self.assertEqual(self.move(0,[.2,0])[1],10)
        self.assertEqual(self.env.next_foot,1)
        self.assertEqual(self.move(0,[.3,0])[1],0)
        self.assertEqual(self.move(1,[.3,.5])[1],10)
        self.assertEqual(self.env.next_foot,0)
        self.assertEqual(self.env.steps,2)

    def test_no_stationary_or_hop_bonus(self):
        self.assertEqual(self.move(0,[.2,0],speed=0)[1],0)
        self.env.reset(seed=1);self.env.next_foot=0;self.env.landing_x[:]=0
        self.assertEqual(self.move(0,[.2,0],airborne_other=True)[1],0)

    def test_swing_budget_cannot_be_farmed(self):
        total=0
        for x in [.05,.1,.05,.1,.15,.05,.15]*3:
            r,_,_=self.env.gait_update(np.array([False,True]),np.array([x,0]),.015,.5,False)
            total+=r
        self.assertLessEqual(total,3.00001)

if __name__ == '__main__': unittest.main()
