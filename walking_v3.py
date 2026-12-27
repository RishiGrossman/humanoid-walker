"""Explicit alternating-foot task with observable gait state and bounded shaping."""
import gymnasium as gym
import numpy as np
from walking_v2 import WalkingReward as PreviousWalkingReward

PROFILE = 'alternating-v3'


class WalkingReward(PreviousWalkingReward):
    def __init__(self, env):
        super().__init__(env)
        old = env.observation_space
        self.observation_space = gym.spaces.Box(
            low=np.concatenate([old.low, np.full(11, -np.inf)]),
            high=np.concatenate([old.high, np.full(11, np.inf)]), dtype=np.float64)

    def observation(self, obs):
        target = np.eye(2)[self.next_foot]
        relative_landings = self.landing_x - self.unwrapped.data.xpos[1, 0]
        return np.concatenate([obs, target, self.previous_contact.astype(float),
            np.minimum(self.air, 2), np.minimum(self.support_air, 2),
            [self.phase_peak], relative_landings])

    def reset(self, **kwargs):
        obs, info = super().reset(**kwargs)
        self.next_foot = int(self.unwrapped.np_random.integers(2))
        self.support_air = np.zeros(2)
        self.phase_peak = 0.0
        self.last_foot = -1
        return self.observation(obs), info

    def gait_update(self, contact, x, dt, vx, terminated):
        """Only the expected foot can complete a step and switch the target."""
        i, other = self.next_foot, 1 - self.next_foot
        advance = float(x[i] - self.landing_x[i])
        shaping, landing = 0.0, 0.0
        credited = -1
        moving = vx > .1 and not terminated
        if moving and not contact[i] and contact[other]:
            # Reward only new forward progress, capped to 3 points per phase.
            progress = float(np.clip(advance / .15, 0, 1))
            shaping = 3 * max(0.0, progress - self.phase_peak)
            self.phase_peak = max(self.phase_peak, progress)
        if contact[i] and not self.previous_contact[i]:
            if (moving and contact[other] and self.air[i] >= .075
                    and self.support_air[i] >= .045 and advance >= .08
                    and x[i] > x[other] + .04):
                landing = 10.0
                self.steps += 1
                self.last_foot = i
                credited = i
                self.next_foot = other
                self.phase_peak = 0.0
        for j in range(2):
            if contact[j] and not self.previous_contact[j]:
                self.landing_x[j] = x[j]
            self.air[j] = 0 if contact[j] else self.air[j] + dt
            self.support_air[j] = 0 if contact[j] else self.support_air[j] + (dt if contact[1-j] else 0)
        self.previous_contact = contact.copy()
        return shaping, landing, credited

    def step(self, action):
        obs, original, terminated, truncated, info = self.env.step(action)
        p = self.unwrapped
        vx, vy = float(info['x_velocity']), float(info['y_velocity'])
        shaping, landing, credited = self.gait_update(self.contacts(),
            p.data.geom_xpos[self.feet, 0], p.dt, vx, terminated)
        forward = float(np.clip(vx, -1, 1.2))
        cost = float(info.get('reward_ctrl', 0)) + float(info.get('reward_contact', 0))
        reward = (.5 if not terminated else -10) + forward + shaping + landing - .5 * min(vy*vy, 4) + cost
        if info.get('motion_guard'):
            reward = -10.0
        info.update(original_reward=original, walking_forward_reward=forward,
                    stepping_bonus=landing, swing_progress_reward=shaping,
                    forward_steps=self.steps, next_foot=self.next_foot,
                    credited_foot=credited)
        return self.observation(obs), float(reward), terminated, truncated, info
