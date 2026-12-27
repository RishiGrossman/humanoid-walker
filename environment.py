"""The same physics and normalization for training, evaluation, and playback."""
from pathlib import Path
import json
from motion import MotionGuard
from walking import WalkingReward, PROFILE

import gymnasium as gym
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecNormalize

ENV_ID = "Humanoid-v5"
EVAL_EPISODE_STEPS = 4000  # 60 seconds at 0.015 seconds per control step


def make_single_env(**kwargs):
    kwargs.setdefault("max_episode_steps", EVAL_EPISODE_STEPS)
    return WalkingReward(MotionGuard(gym.make(ENV_ID, **kwargs)))


def make_envs(count=1, seed=0, log_dir=None, parallel=False, unlimited=False):
    return make_vec_env(
        make_single_env,
        n_envs=count,
        env_kwargs={"max_episode_steps": -1} if unlimited else None,
        seed=seed,
        monitor_dir=str(log_dir) if log_dir else None,
        vec_env_cls=SubprocVecEnv if parallel else DummyVecEnv,
    )


def load_agent_env(checkpoint, *, seed=10000, render_mode=None):
    """Freeze observation statistics; report rewards in original environment units."""
    checkpoint = Path(checkpoint)
    for name in ("model.zip", "normalize.pkl"):
        if not (checkpoint / name).is_file():
            raise FileNotFoundError(f"Missing {checkpoint / name}; select a checkpoint directory.")
    metadata = json.loads((checkpoint / "metadata.json").read_text())
    profile = metadata.get('motion_profile')
    if profile == PROFILE:
        factory = make_single_env
    elif profile == 'speed-balanced-arms-v8':
        from walking_v8 import WalkingReward as LegacySpeedV8
        factory = lambda **kw: LegacySpeedV8(MotionGuard(gym.make(ENV_ID, max_episode_steps=4000, **kw)))
    elif profile == 'speed-v7':
        from walking_v7 import WalkingReward as LegacySpeedV7
        factory = lambda **kw: LegacySpeedV7(MotionGuard(gym.make(ENV_ID, max_episode_steps=4000, **kw)))
    elif profile == 'speed-right-arm-v6':
        from walking_v6 import WalkingReward as LegacySpeedReward
        factory = lambda **kw: LegacySpeedReward(MotionGuard(gym.make(ENV_ID, **kw)))
    elif profile == 'arm-posture-v5':
        from walking_v5 import WalkingReward as LegacyPostureReward
        factory = lambda **kw: LegacyPostureReward(
            MotionGuard(gym.make(ENV_ID, **kw)))
    elif profile == 'arm-sync-v4':
        from walking_v4 import WalkingReward as LegacyArmReward
        factory = lambda **kw: LegacyArmReward(MotionGuard(gym.make(ENV_ID, **kw)))
    elif profile == 'alternating-v3':
        from walking_v3 import WalkingReward as LegacyAlternatingReward
        factory = lambda **kw: LegacyAlternatingReward(MotionGuard(gym.make(ENV_ID, **kw)))
    elif profile == 'walking-v2':
        from walking_v2 import WalkingReward as LegacyWalkingReward
        factory = lambda **kw: LegacyWalkingReward(MotionGuard(gym.make(ENV_ID, **kw)))
    elif profile == 'guarded-v1':
        factory = lambda **kw: MotionGuard(gym.make(ENV_ID, **kw))
    else:
        factory = lambda **kw: gym.make(ENV_ID, **kw)
    base = DummyVecEnv([lambda: factory(
        render_mode=render_mode, width=960, height=720,
    )])
    base.seed(seed)
    env = VecNormalize.load(str(checkpoint / "normalize.pkl"), base)
    env.training = False
    env.norm_reward = False
    return env
