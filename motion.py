"""Conservative simulation guards, not validated human physiological limits."""
import gymnasium as gym
import numpy as np

PROFILE = 'guarded-v1'


class MotionGuard(gym.Wrapper):
    # Engineering thresholds; angular acceleration includes collision impulses.
    MAX_SPEED = 20.0  # rad/s
    MAX_ACCELERATION = 2000.0  # rad/s^2, averaged over one control interval
    MAX_CONTROL_CHANGE = 0.04  # per 15 ms, full -0.4 to +0.4 reversal takes 0.3 s
    LIMIT_TOLERANCE = np.deg2rad(5)

    def __init__(self, env):
        super().__init__(env)
        m = self.unwrapped.model
        self.joints = np.flatnonzero(m.jnt_limited)
        self.dofs = m.jnt_dofadr[self.joints]
        self.positions = m.jnt_qposadr[self.joints]
        self.previous_action = np.zeros(self.action_space.shape)

    def reset(self, **kwargs):
        self.previous_action[:] = 0
        return self.env.reset(**kwargs)

    def step(self, action):
        action = np.asarray(action)
        if not np.isfinite(action).all():
            raise ValueError('Motor commands must be finite')
        requested = np.clip(action, self.action_space.low, self.action_space.high)
        applied = self.previous_action + np.clip(requested - self.previous_action,
            -self.MAX_CONTROL_CHANGE, self.MAX_CONTROL_CHANGE)
        self.previous_action = applied.copy()
        physics = self.unwrapped
        before = physics.data.qvel[self.dofs].copy()
        obs, reward, terminated, truncated, info = self.env.step(applied)
        speed = physics.data.qvel[self.dofs]
        acceleration = (speed - before) / physics.dt
        angles = physics.data.qpos[self.positions]
        limits = physics.model.jnt_range[self.joints]
        reasons = []
        if not np.isfinite(obs).all(): reasons.append('nonfinite_state')
        if np.any(np.abs(speed) > self.MAX_SPEED): reasons.append('joint_speed')
        if np.any(np.abs(acceleration) > self.MAX_ACCELERATION): reasons.append('joint_acceleration')
        if np.any(angles < limits[:, 0] - self.LIMIT_TOLERANCE) or np.any(angles > limits[:, 1] + self.LIMIT_TOLERANCE):
            reasons.append('joint_limit')
        info['motion_guard'] = reasons
        info['max_joint_speed_rad_s'] = float(np.max(np.abs(speed)))
        info['max_joint_acceleration_rad_s2'] = float(np.max(np.abs(acceleration)))
        if reasons:
            terminated = True
            reward = -10.0
        return obs, reward, terminated, truncated, info
