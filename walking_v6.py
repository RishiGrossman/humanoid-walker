
"""Faster walking with additional right-arm coordination."""

import numpy as np
from walking_v5 import (
    WalkingReward as PreviousReward,
    coordination_scores,
    coordination_bonus,
)

PROFILE = "speed-right-arm-v6"


def right_arm_scores(foot, position, velocity, valid=True):
    if not valid:
        return 0.0, 0.0

    if not np.isfinite([position, velocity]).all():
        return 0.0, 0.0

    if abs(position) > .5 or abs(velocity) > 2:
        return 0.0, 0.0

    direction = 1 if foot == 1 else -1

    swing = np.clip(direction * velocity / .35, 0, 1)
    pose = np.clip(direction * position / .10, 0, 1)

    return float(swing), float(pose)


class WalkingReward(PreviousReward):

    def reset(self, **kwargs):
        self.time_since_stride = 10.0
        return super().reset(**kwargs)

    def step(self, action):
        swinging_foot = self.next_foot

        obs, reward, terminated, truncated, info = super().step(action)

        vx = float(info["x_velocity"])
        valid = not terminated and not info.get("motion_guard")

        progress = info["swing_progress_reward"]
        landing = info["stepping_bonus"]

        if landing > 0:
            self.time_since_stride = 0.0
        else:
            self.time_since_stride += self.unwrapped.dt

        # Favor speed while preserving alternating footsteps.
        gait = np.clip(1 - self.time_since_stride / .75, 0, 1)

        speed_target = 2.5 * np.clip(vx, 0, 2.5)
        old_forward = max(0, info["walking_forward_reward"])

        speed_bonus = (
            max(0, speed_target - old_forward)
            * (.25 + .75 * gait)
            if valid else 0.0
        )

        # Independently encourage the right arm to swing
        # opposite the corresponding leg.
        positions, velocities, low_hands = self.arm_motion()

        swing, pose = right_arm_scores(
            swinging_foot,
            positions[0],
            velocities[0],
            valid and low_hands and vx > .1,
        )

        right_bonus = (
            .75 * progress * swing
            + (3.0 * pose if landing > 0 else 0.0)
        )

        info.update(
            speed_bonus=float(speed_bonus),
            right_arm_bonus=float(right_bonus),
            right_arm_swing_score=swing,
        )

        return (
            obs,
            float(reward + speed_bonus + right_bonus),
            terminated,
            truncated,
            info,
        )
