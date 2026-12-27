"""Train a full-body MuJoCo humanoid with PPO. Run --help for options."""
import argparse
import csv
from datetime import datetime
import json
import os
from pathlib import Path
import time

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.logger import configure
from stable_baselines3.common.vec_env import VecNormalize, sync_envs_normalization

from environment import ENV_ID, make_envs, EVAL_EPISODE_STEPS
from checkpoints import best_checkpoint
from walking import PROFILE


def save_bundle(model, env, destination, evaluation_reward=None):
    """Keep policy and its observation statistics together, including on Ctrl+C."""
    destination.mkdir(parents=True, exist_ok=True)
    model.save(destination / "model.zip")
    env.save(str(destination / "normalize.pkl"))
    (destination / "metadata.json").write_text(json.dumps({
        "environment": ENV_ID, "steps": model.num_timesteps,
        "algorithm": "PPO", "normalization_required": True,
        "evaluation_reward": evaluation_reward,
        "motion_profile": PROFILE,
        "evaluation_max_steps": EVAL_EPISODE_STEPS,
        "training_max_steps": None,
    }, indent=2) + "\n")


def evaluate(model, env, episodes):
    env.seed(10000)
    returns, lengths, distances, foot_steps, synced_steps = [], [], [], [], []
    arm_quality = []
    gait_metrics = []
    for _ in range(episodes):
        obs = env.reset()
        total, length, distance = 0.0, 0, 0.0
        while True:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, done, info = env.step(action)
            total += float(reward[0])
            length += 1
            # Integrating velocity measures displacement from the randomized reset.
            distance += float(info[0].get("x_velocity", 0.0)) * 0.015
            if "gait_quality_cost" in info[0]:
                gait_metrics.append([info[0][k] for k in ("torso_tilt_deg", "vertical_speed_m_s", "torso_rotation_rad_s", "foot_slip_m_s", "airborne_fraction")])
            if info[0].get("arm_progress_eligible"):
                arm_quality.append([info[0]["right_arm_quality"],info[0]["left_arm_quality"]])
            if done[0]:
                break
        returns.append(total)
        lengths.append(length)
        distances.append(distance)
        foot_steps.append(info[0].get("forward_steps", 0))
        synced_steps.append(info[0].get("arm_synced_steps", 0))
    return {
        "reward": float(np.mean(returns)),
        "episode_steps": float(np.mean(lengths)),
        "distance_m": float(np.mean(distances)),
        "mean_speed_m_s": float(np.mean(np.array(distances)/(np.array(lengths)*.015))),
        "alternating_steps": float(np.mean(foot_steps)),
        "arm_synced_steps": float(np.mean(synced_steps)),
        "right_arm_quality": float(np.mean(arm_quality,axis=0)[0]) if arm_quality else 0.0,
        "left_arm_quality": float(np.mean(arm_quality,axis=0)[1]) if arm_quality else 0.0,
        "arm_quality_samples": len(arm_quality),
        **({k: float(v) for k,v in zip(("torso_tilt_deg", "vertical_speed_m_s", "torso_rotation_rad_s", "foot_slip_m_s", "airborne_fraction"), np.mean(gait_metrics,axis=0))} if gait_metrics else {}),
        "full_episode_fraction": float(np.mean(np.array(lengths) == EVAL_EPISODE_STEPS)),
    }


class EvaluateAndSave(BaseCallback):
    def __init__(self, eval_env, run, every, episodes, attempts=None, planned_steps=None, hours=None):
        super().__init__()
        self.eval_env, self.run = eval_env, run
        self.every, self.episodes = every, episodes
        self.last, self.best = 0, -np.inf
        self.started = time.monotonic()
        self.deadline = time.time() + hours * 3600 if hours else None
        self.hours = hours
        self.attempts, self.planned_steps = attempts, planned_steps
        self.completed, self.last_status = 0, 0

    def _on_training_start(self):
        self.last = self.num_timesteps
        self.initial_steps = self.num_timesteps
        self.status("training")

    def status(self, state):
        path = self.run / "status.json"
        temporary = path.with_suffix(".tmp")
        temporary.write_text(json.dumps(dict(
            state=state, pid=os.getpid(), steps=self.num_timesteps,
            new_steps=self.num_timesteps - self.initial_steps,
            attempts=self.completed, target_attempts=self.attempts,
            target_steps=self.planned_steps, target_hours=self.hours, deadline=self.deadline,
            remaining_seconds=max(0, self.deadline-time.time()) if self.deadline else None, updated=time.time(),
            elapsed_seconds=round(time.monotonic() - self.started, 1),
        )))
        temporary.replace(path)
        self.last_status = time.monotonic()

    def _on_step(self):
        self.completed += sum("episode" in info for info in self.locals["infos"])
        if time.monotonic() - self.last_status >= 1:
            self.status("training")
        if (self.run / "STOP").exists() or (self.attempts and self.completed >= self.attempts) or (self.deadline and time.time() >= self.deadline):
            return False
        if self.num_timesteps - self.last >= self.every:
            self.check()
        return True

    def check(self):
        sync_envs_normalization(self.training_env, self.eval_env)
        metrics = evaluate(self.model, self.eval_env, self.episodes)
        metrics = {"steps": self.num_timesteps, **metrics,
                   "elapsed_seconds": round(time.monotonic() - self.started, 2)}
        path = self.run / "evaluations.csv"
        exists = path.exists()
        with path.open("a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(metrics))
            if not exists:
                writer.writeheader()
            writer.writerow(metrics)
        for key, value in metrics.items():
            if key not in ("steps", "elapsed_seconds"):
                self.logger.record(f"eval/{key}", value)
        save_bundle(self.model, self.training_env,
                    self.run / "checkpoints" / f"step_{self.num_timesteps:09d}")
        if metrics["reward"] > self.best:
            self.best = metrics["reward"]
            save_bundle(self.model, self.training_env, self.run / "best", metrics["reward"])
        self.last = self.num_timesteps
        print("\nEvaluation: " + json.dumps(metrics), flush=True)


def positive(value):
    value = int(value)
    if value <= 0:
        raise argparse.ArgumentTypeError("must be positive")
    return value


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--steps", type=positive, default=3_000_000,
                   help="additional environment steps (rounded up to a rollout)")
    p.add_argument("--hours", type=float, help="elapsed-time limit in hours; overrides steps")
    p.add_argument("--attempts", type=positive, help="stop after this many completed training episodes; overrides steps")
    p.add_argument("--run", type=Path, help="new output directory (automatically chosen by default)")
    start = p.add_mutually_exclusive_group()
    start.add_argument("--resume", type=Path, help="explicit checkpoint; otherwise auto-select the best saved model")
    start.add_argument("--from-scratch", action="store_true", help="start a new brain instead of the automatic best model")
    p.add_argument("--envs", type=positive, default=8)
    p.add_argument("--rollout", type=positive, default=512, help="steps per environment per update")
    p.add_argument("--eval-every", type=positive, default=100_000)
    p.add_argument("--eval-episodes", type=positive, default=5)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--parallel", action="store_true", help="use worker processes for physics")
    args = p.parse_args()
    if args.hours is not None and (not np.isfinite(args.hours) or args.hours <= 0):
        p.error("--hours must be finite and positive")
    if args.hours and args.attempts:
        p.error("choose --hours or --attempts")
    if args.run is None:
        args.run = Path("runs/humanoid")
        if args.run.exists() and any(args.run.iterdir()):
            args.run = Path("runs") / datetime.now().strftime("session-%Y%m%d-%H%M%S-%f")
    if not args.resume and not args.from_scratch:
        chosen = best_checkpoint(Path(__file__).resolve().parent / "runs")
        if chosen:
            args.resume = chosen["path"]
            print(f"Auto-resuming best model: {args.resume} (evaluation reward {chosen['reward']:.2f})", flush=True)
        else:
            print("No scored checkpoint found; starting from scratch.", flush=True)
    if args.envs * args.rollout < 64 or (args.envs * args.rollout) % 64:
        p.error("envs × rollout must be a positive multiple of the batch size, 64")
    if args.run.exists() and any(args.run.iterdir()):
        p.error("--run must be empty or new; use --resume OLD_CHECKPOINT --run NEW_DIRECTORY")
    if args.resume:
        for filename in ("model.zip", "normalize.pkl"):
            if not (args.resume / filename).is_file():
                p.error(f"missing {args.resume / filename}")

    torch.set_num_threads(1)
    args.run.mkdir(parents=True, exist_ok=True)
    (args.run / "config.json").write_text(json.dumps({
        **vars(args), "environment": ENV_ID,
    }, default=str, indent=2) + "\n")
    base = make_envs(args.envs, args.seed, args.run / "episodes", args.parallel, unlimited=True)
    transfer = bool(args.resume and json.loads((args.resume / "metadata.json").read_text()).get("motion_profile") != PROFILE)
    if args.resume and not transfer:
        env = VecNormalize.load(str(args.resume / "normalize.pkl"), base)
        env.training, env.norm_reward = True, True
        model = PPO.load(args.resume / "model.zip", env=env, device="cpu",
                         n_steps=args.rollout, seed=args.seed, target_kl=0.03)
    else:
        env = VecNormalize(base, norm_obs=True, norm_reward=True, clip_obs=10, gamma=0.99)
        model = PPO(
            "MlpPolicy", env, learning_rate=1e-4, n_steps=args.rollout,
            batch_size=256 if args.envs * args.rollout >= 256 else 64,
            n_epochs=10, gamma=0.99, gae_lambda=0.95,
            clip_range=0.2, ent_coef=0.001, use_sde=True, sde_sample_freq=4,
            target_kl=0.03,
            policy_kwargs=dict(net_arch=dict(pi=[256, 256], vf=[256, 256]),
                               log_std_init=-1.5, ortho_init=False),
            seed=args.seed, device="cpu", verbose=1,
        )
        if transfer:
            previous = PPO.load(args.resume / "model.zip", device="cpu")
            weights = {k: v for k, v in previous.policy.state_dict().items()
                       if k.startswith(("mlp_extractor.policy_net", "action_net"))}
            new_weights = model.policy.state_dict()
            for key, weight in weights.items():
                if weight.shape != new_weights[key].shape:
                    padded = torch.zeros_like(new_weights[key])
                    padded[:, :weight.shape[1]] = weight
                    weights[key] = padded
            model.policy.load_state_dict(weights, strict=False)
            from environment import load_agent_env
            prior_env = load_agent_env(args.resume)
            n = len(prior_env.obs_rms.mean)
            env.obs_rms.mean[:n] = prior_env.obs_rms.mean
            env.obs_rms.var[:n] = prior_env.obs_rms.var
            env.obs_rms.count = prior_env.obs_rms.count
            prior_env.close()
            print("Transferred actor and observation scaling; reset critic, optimizer, reward scaling and exploration.")
    model.set_logger(configure(str(args.run / "logs"), ["stdout", "csv", "tensorboard"]))
    eval_env = VecNormalize(make_envs(seed=args.seed + 10_000), training=False, norm_reward=False)
    callback = EvaluateAndSave(eval_env, args.run, args.eval_every, args.eval_episodes,
                               args.attempts, None if args.attempts or args.hours else args.steps, args.hours)
    interrupted = False
    try:
        model.learn(total_timesteps=10**15 if (args.hours or args.attempts) else args.steps, callback=callback,
                    reset_num_timesteps=transfer or not bool(args.resume), log_interval=10)
        # Include the final update, even if the run is shorter than eval-every.
        callback.check()
        model.logger.dump(model.num_timesteps)
    except KeyboardInterrupt:
        interrupted = True
        print("\nInterrupted; saving the current policy and observation statistics.")
    finally:
        save_bundle(model, env, args.run / "latest")
        callback.status("stopped" if interrupted or (args.run / "STOP").exists() else "finished")
        env.close()
        eval_env.close()
    print(f"{'Stopped' if interrupted else 'Finished'}. Checkpoint: {args.run / 'latest'}")


if __name__ == "__main__":
    main()
