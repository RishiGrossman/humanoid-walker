"""Alternating steps with a bounded, contralateral arm-coordination bonus."""
import mujoco
import numpy as np
from walking_v3 import WalkingReward as AlternatingReward

PROFILE = 'arm-sync-v4'


def coordination_scores(foot, positions, velocities, low_hands=True):
    """Right foot pairs with left arm; never reward frantic or overhead swings."""
    if not low_hands or not np.isfinite(positions).all() or not np.isfinite(velocities).all():
        return 0.0, 0.0
    if np.max(np.abs(velocities)) > 2.0 or np.max(np.abs(positions)) > .5:
        return 0.0, 0.0
    opposite = 1 - foot
    forward = np.clip(velocities[opposite] / .3, 0, 1)
    backward = np.clip(-velocities[foot] / .3, 0, 1)
    swing = float(np.sqrt(forward * backward))
    pose = float(np.sqrt(np.clip(positions[opposite] / .08, 0, 1) *
                         np.clip(-positions[foot] / .08, 0, 1)))
    return swing, pose


def coordination_bonus(progress, landing, swing_score, pose_score, valid=True):
    if not valid:
        return 0.0
    # Base phase progress totals <=3; landing bonus is paid once per valid step.
    return .25 * max(0, progress) * swing_score + (2 * pose_score if landing > 0 else 0)


class WalkingReward(AlternatingReward):
    def __init__(self, env):
        super().__init__(env)
        m = self.unwrapped.model
        self.hands = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, n)
                      for n in ('right_hand', 'left_hand')]
        self.shoulders = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, n)
                          for n in ('right_upper_arm', 'left_upper_arm')]
        self.torso = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, 'torso')

    def reset(self, **kwargs):
        obs, info = super().reset(**kwargs)
        self.synced_steps = 0
        return obs, info

    def arm_motion(self):
        p = self.unwrapped
        forward = p.data.xmat[self.torso].reshape(3, 3)[:, 0]
        positions, velocities = [], []
        low_hands = True
        body_v = np.zeros(6)
        mujoco.mj_objectVelocity(p.model, p.data, mujoco.mjtObj.mjOBJ_BODY, self.torso, body_v, 0)
        for hand, shoulder in zip(self.hands, self.shoulders):
            hand_v = np.zeros(6)
            mujoco.mj_objectVelocity(p.model, p.data, mujoco.mjtObj.mjOBJ_GEOM, hand, hand_v, 0)
            relative = p.data.geom_xpos[hand] - p.data.xpos[shoulder]
            # Subtract torso rotation and translation, so leaning/turning alone cannot score.
            offset = p.data.geom_xpos[hand] - p.data.xipos[self.torso]
            rigid_velocity = body_v[3:] + np.cross(body_v[:3], offset)
            velocities.append(float(np.dot(hand_v[3:] - rigid_velocity, forward)))
            positions.append(float(np.dot(relative, forward)))
            low_hands &= p.data.geom_xpos[hand, 2] <= p.data.xpos[shoulder, 2] + .05
        return np.array(positions), np.array(velocities), low_hands

    def step(self, action):
        swinging_foot = self.next_foot
        obs, reward, terminated, truncated, info = super().step(action)
        positions, velocities, low_hands = self.arm_motion()
        swing, pose = coordination_scores(swinging_foot, positions, velocities, low_hands)
        valid = not terminated and not info.get('motion_guard') and info['x_velocity'] > .1
        bonus = coordination_bonus(info['swing_progress_reward'], info['stepping_bonus'], swing, pose, valid)
        if valid and info['stepping_bonus'] > 0 and pose >= .5:
            self.synced_steps += 1
        info.update(arm_sync_bonus=bonus, arm_sync_score=swing,
                    arm_pose_score=pose, arm_synced_steps=self.synced_steps)
        return obs, reward + bonus, terminated, truncated, info
