"""Forward-walking reward. Foot movement alone never earns a stepping bonus."""
import gymnasium as gym
import mujoco
import numpy as np

PROFILE = 'walking-v2'


class WalkingReward(gym.Wrapper):
    def __init__(self, env):
        super().__init__(env)
        m = self.unwrapped.model
        self.feet = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, name)
                     for name in ('right_foot', 'left_foot')]
        self.floor = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, 'floor')

    def contacts(self):
        data = self.unwrapped.data
        return np.array([any(self.floor in (c.geom1, c.geom2) and foot in (c.geom1, c.geom2)
            for c in data.contact[:data.ncon]) for foot in self.feet])

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self.air = np.zeros(2)
        self.last_foot = -1
        self.previous_contact = self.contacts()
        self.landing_x = self.unwrapped.data.geom_xpos[self.feet, 0].copy()
        self.steps = 0
        return obs, info

    def step(self, action):
        obs, original, terminated, truncated, info = self.env.step(action)
        p = self.unwrapped
        contact = self.contacts()
        vx, vy = float(info['x_velocity']), float(info['y_velocity'])
        bonus = 0.0
        for i in range(2):
            if contact[i] and not self.previous_contact[i]:
                advance = p.data.geom_xpos[self.feet[i], 0] - self.landing_x[i]
                if i != self.last_foot and self.air[i] >= .075 and advance >= .08 and vx > .15 and not terminated:
                    bonus += .5
                    self.last_foot = i
                    self.steps += 1
                self.landing_x[i] = p.data.geom_xpos[self.feet[i], 0]
            self.air[i] = 0 if contact[i] else self.air[i] + p.dt
        self.previous_contact = contact
        # Cap useful speed so sprinting wildly is not more rewarding than walking.
        forward = 4.0 * np.clip(vx, -1.0, 1.2)
        upright = .5 if not terminated else 0.0
        lateral = -.5 * min(vy * vy, 4.0)
        cost = float(info.get('reward_ctrl', 0)) + float(info.get('reward_contact', 0))
        reward = upright + forward + bonus + lateral + cost
        if terminated:
            reward -= 5.0
        if info.get('motion_guard'):
            reward = -10.0
        info.update(original_reward=original, walking_forward_reward=float(forward),
                    stepping_bonus=bonus, forward_steps=self.steps)
        return obs, float(reward), terminated, truncated, info
