"""Arm synchronization plus soft posture preferences, not anatomical hard limits."""
import mujoco
import numpy as np
from walking_v4 import WalkingReward as ArmSyncReward, coordination_scores, coordination_bonus

PROFILE = 'arm-posture-v5'


def posture_cost(flexion_degrees, hand_height):
    """Prefer relaxed elbows and hands below shoulders; bounded cost per arm."""
    folding = np.clip((np.asarray(flexion_degrees) - 100) / 50, 0, 1)
    raised = np.clip((np.asarray(hand_height) + .05) / .30, 0, 1)
    return float(np.sum(.15 * folding + .25 * raised))


class WalkingReward(ArmSyncReward):
    def __init__(self, env):
        super().__init__(env)
        self.elbows = [mujoco.mj_name2id(self.unwrapped.model, mujoco.mjtObj.mjOBJ_BODY, n)
                       for n in ('right_lower_arm', 'left_lower_arm')]

    def arm_posture(self):
        data = self.unwrapped.data
        up = data.xmat[self.torso].reshape(3, 3)[:, 2]
        flexions, heights = [], []
        for shoulder, elbow, hand in zip(self.shoulders, self.elbows, self.hands):
            upper = data.xpos[elbow] - data.xpos[shoulder]
            lower = data.geom_xpos[hand] - data.xpos[elbow]
            cosine = np.dot(upper, lower) / max(1e-9, np.linalg.norm(upper)*np.linalg.norm(lower))
            flexions.append(float(np.degrees(np.arccos(np.clip(cosine, -1, 1)))))
            heights.append(float(np.dot(data.geom_xpos[hand]-data.xpos[shoulder], up)))
        return flexions, heights

    def step(self, action):
        obs, reward, terminated, truncated, info = super().step(action)
        flexions, heights = self.arm_posture()
        cost = posture_cost(flexions, heights) if not terminated else 0.0
        info.update(arm_posture_cost=cost, right_elbow_flexion_deg=flexions[0],
                    left_elbow_flexion_deg=flexions[1])
        return obs, reward-cost, terminated, truncated, info
