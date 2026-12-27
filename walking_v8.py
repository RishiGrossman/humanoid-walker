"""Stronger speed incentive and balanced, step-linked arm coordination."""
import numpy as np
from walking_v7 import WalkingReward as PreviousReward, right_arm_scores
from walking_v5 import coordination_scores, coordination_bonus

PROFILE = 'speed-balanced-arms-v8'


def speed_bonus(vx, old_forward, gait, valid=True):
    if not valid:
        return 0.0
    target = 5.0 * np.clip(vx, 0, 3.0)
    return float(max(0, target-max(0, old_forward)) * (.25+.75*np.clip(gait,0,1)))


def arm_qualities(foot, positions, velocities, low_hands, valid=True):
    swing, pose = np.zeros(2), np.zeros(2)
    if not valid:
        return swing, pose
    for arm in range(2):
        pos, vel = positions[arm], velocities[arm]
        if not low_hands[arm] or not np.isfinite([pos,vel]).all() or abs(pos)>.5 or abs(vel)>2:
            continue
        direction = -1 if arm == foot else 1
        swing[arm] = np.clip(direction*vel/.35,0,1)
        pose[arm] = np.clip(direction*pos/.10,0,1)
    return swing, pose


def paired_bonus(progress, landing, swing, pose):
    # One useful arm can earn a small signal; both correct arms earn the full reward.
    quality = lambda v: .5*float(np.mean(v)) + .5*float(np.min(v))
    return max(0,progress)*quality(swing) + (5*quality(pose) if landing>0 else 0)


class WalkingReward(PreviousReward):
    def reset(self, **kwargs):
        obs, info = super().reset(**kwargs)
        self.balanced_steps = 0
        return obs, info

    def step(self, action):
        foot = self.next_foot
        obs, reward, terminated, truncated, info = super().step(action)
        valid = not terminated and not info.get('motion_guard')
        gait = np.clip(1-self.time_since_stride/.75,0,1)
        new_speed = speed_bonus(info['x_velocity'],info['walking_forward_reward'],gait,valid)
        positions, velocities, _ = self.arm_motion()
        data = self.unwrapped.data
        low = [data.geom_xpos[h,2] <= data.xpos[s,2]+.05 for h,s in zip(self.hands,self.shoulders)]
        arm_valid = valid and info['x_velocity']>.1
        swing, pose = arm_qualities(foot, positions, velocities, low, arm_valid)
        new_arms = paired_bonus(info['swing_progress_reward'],info['stepping_bonus'],swing,pose)
        reward += new_speed-info['speed_bonus'] + new_arms-info['arm_sync_bonus']-info['right_arm_bonus']
        if arm_valid and info['stepping_bonus']>0 and min(pose)>=.5:
            self.balanced_steps += 1
        info.update(speed_bonus=new_speed, arm_sync_bonus=new_arms, right_arm_bonus=0.0,
                    arm_synced_steps=self.balanced_steps,
                    right_arm_quality=float(swing[0]), left_arm_quality=float(swing[1]),
                    arm_progress_eligible=bool(arm_valid and info['swing_progress_reward']>0))
        return obs, float(reward), terminated, truncated, info
