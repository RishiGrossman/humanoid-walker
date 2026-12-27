"""Watch, record, or evaluate a saved humanoid (or a random-action baseline)."""
import argparse
import json
from pathlib import Path
import time

import imageio.v2 as imageio
import numpy as np
from stable_baselines3 import PPO
import torch

from environment import load_agent_env
from rendering import frame


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path)
    p.add_argument("--random", action="store_true", help="show an untrained baseline")
    p.add_argument("--episodes", type=int, default=3)
    p.add_argument("--seed", type=int, default=10_000)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--video", type=Path, help="save an MP4 without opening a window")
    mode.add_argument("--headless", action="store_true", help="evaluate without rendering")
    mode.add_argument("--native-window", action="store_true", help="explicitly open an OpenGL window; requires desktop graphics access")
    p.add_argument("--report", type=Path, help="save episode metrics as JSON")
    args = p.parse_args()
    if not args.random and args.checkpoint is None:
        from checkpoints import best_checkpoint
        chosen = best_checkpoint(Path(__file__).resolve().parent / "runs")
        if not chosen:
            p.error("No compatible model found. Pass --checkpoint RUN/best.")
        args.checkpoint = chosen["path"]
    if args.episodes <= 0:
        p.error("--episodes must be positive")
    if not args.headless and not args.native_window and not args.video:
        args.video = Path("humanoid.mp4")
    torch.set_num_threads(1)
    render_mode = "human" if args.native_window else None
    if args.random:
        import gymnasium as gym
        from stable_baselines3.common.vec_env import DummyVecEnv
        from environment import make_single_env
        env = DummyVecEnv([lambda: make_single_env(render_mode=render_mode, width=960, height=720)])
        env.seed(args.seed)
        env.action_space.seed(args.seed)
        model = None
    else:
        env = load_agent_env(args.checkpoint, seed=args.seed, render_mode=render_mode)
        model = PPO.load(args.checkpoint / "model.zip", device="cpu")
    dt = env.get_attr("dt")[0]
    writer, results = None, []
    try:
        if args.video:
            args.video.parent.mkdir(parents=True, exist_ok=True)
            writer = imageio.get_writer(str(args.video), fps=1 / (dt * 2), codec="libx264")
        for episode in range(args.episodes):
            obs = env.reset()
            score, distance, steps = 0.0, 0.0, 0
            while True:
                tick = time.monotonic()
                if writer and steps % 2 == 0:
                    writer.append_data(frame(env.envs[0].unwrapped,
                        f"Episode {episode + 1}  |  {steps * dt:.2f}s  |  reward {score:.0f}"))
                action = (np.array([env.action_space.sample()]) if model is None
                          else model.predict(obs, deterministic=True)[0])
                obs, reward, done, infos = env.step(action)
                score += float(reward[0])
                steps += 1
                distance += float(infos[0].get("x_velocity", 0)) * dt
                if render_mode == "human":
                    time.sleep(max(0, dt - (time.monotonic() - tick)))
                if done[0]:
                    break
            result = dict(arm_synced_steps=infos[0].get("arm_synced_steps", 0), alternating_steps=infos[0].get("forward_steps", 0), episode=episode + 1, reward=round(score, 2), steps=steps,
                          seconds=round(steps * dt, 2), distance_m=round(distance, 3),
                          mean_speed_m_s=round(distance / (steps * dt), 3),
                          reached_time_limit=bool(infos[0].get("TimeLimit.truncated", False)))
            results.append(result)
            print(json.dumps(result), flush=True)
    finally:
        if writer:
            writer.close()
        env.close()
    summary = {"policy": "random" if args.random else str(args.checkpoint),
               "seed": args.seed, "episodes": results,
               "mean_reward": float(np.mean([r["reward"] for r in results])),
               "mean_steps": float(np.mean([r["steps"] for r in results])),
               "mean_distance_m": float(np.mean([r["distance_m"] for r in results]))}
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({k: v for k, v in summary.items() if k != "episodes"}, indent=2))
    if args.video:
        print(f"Video saved: {args.video.resolve()}")


if __name__ == "__main__":
    main()
