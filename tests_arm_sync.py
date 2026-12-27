import unittest
import numpy as np
from walking import coordination_scores, coordination_bonus
from environment import make_single_env

class ArmSyncTests(unittest.TestCase):
    def test_opposite_arm_and_leg(self):
        p=np.array([-.1,.1]);v=np.array([-.3,.3])
        self.assertEqual(coordination_scores(0,p,v),(1.,1.))
        self.assertEqual(coordination_scores(1,p,v),(0.,0.))
        self.assertEqual(coordination_scores(1,-p,-v),(1.,1.))

    def test_arm_waving_cannot_score_without_steps(self):
        self.assertEqual(coordination_bonus(0,0,1,1),0)
        self.assertEqual(coordination_bonus(3,10,1,1,False),0)
        self.assertLessEqual(coordination_bonus(3,10,1,1),2.75)

    def test_extreme_and_overhead_motion(self):
        for pos,vel,low in [([-.1,.1],[-3,3],True),([-.6,.6],[-.3,.3],True),([-.1,.1],[-.3,.3],False)]:
            self.assertEqual(coordination_scores(0,np.array(pos),np.array(vel),low),(0,0))

    def test_real_physics(self):
        e=make_single_env()
        try:
            o,_=e.reset(seed=3)
            self.assertEqual(o.shape,(359,))
            for _ in range(300):
                o,r,t,tr,i=e.step(e.action_space.sample())
                self.assertTrue(np.isfinite(o).all())
                self.assertTrue(np.isfinite(r))
                if i['stepping_bonus']==0 and i['swing_progress_reward']==0:
                    self.assertEqual(i['arm_sync_bonus'],0)
                if t or tr:o,_=e.reset()
        finally:e.close()

if __name__=='__main__':unittest.main()
