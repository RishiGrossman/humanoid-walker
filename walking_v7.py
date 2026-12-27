"""Prioritize forward speed while retaining gait and arm-posture safeguards."""
import numpy as np
from walking_v6 import WalkingReward as PreviousReward, right_arm_scores
from walking_v5 import coordination_scores, coordination_bonus

PROFILE = 'speed-v7'


def speed_bonus(vx, old_forward, gait, valid=True):
    if not valid:
        return 0.0
    target = 4.0 * np.clip(vx, 0, 3.0)
    return float(max(0, target-max(0, old_forward)) * (.25 + .75*np.clip(gait,0,1)))


class WalkingReward(PreviousReward):
    def step(self, action):
        obs, reward, terminated, truncated, info = super().step(action)
        gait = np.clip(1-self.time_since_stride/.75,0,1)
        extra = speed_bonus(info['x_velocity'], info['walking_forward_reward'], gait,
                            not terminated and not info.get('motion_guard'))
        reward += extra-info['speed_bonus']
        info['speed_bonus'] = extra
        return obs, float(reward), terminated, truncated, info
