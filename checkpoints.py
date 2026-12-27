"""Choose the strongest complete Humanoid checkpoint by evaluation reward."""
import csv
import json
import math
from pathlib import Path
from walking import PROFILE


def best_checkpoint(runs):
    candidates = []
    for checkpoint in Path(runs).glob("*/best"):
        if checkpoint.is_symlink() or checkpoint.parent.is_symlink():
            continue
        if not all((checkpoint / name).is_file() for name in ("model.zip", "normalize.pkl", "metadata.json")):
            continue
        try:
            metadata = json.loads((checkpoint / "metadata.json").read_text())
            if metadata.get("environment") != "Humanoid-v5":
                continue
            if metadata.get("motion_profile") != PROFILE:
                continue
            reward = metadata.get("evaluation_reward")
            if reward is None:
                # Older bundles recorded their best score only in the run CSV.
                with (checkpoint.parent / "evaluations.csv").open() as f:
                    rewards = []
                    for row in csv.DictReader(f):
                        try:
                            value = float(row["reward"])
                            if math.isfinite(value):
                                rewards.append(value)
                        except (KeyError, TypeError, ValueError):
                            continue
                reward = max(rewards)
            reward = float(reward)
            if math.isfinite(reward):
                candidates.append((reward, int(metadata.get("steps", 0)), str(checkpoint)))
        except (OSError, ValueError, TypeError):
            continue
    if not candidates:
        return None
    reward, _, path = max(candidates)
    return {"path": Path(path), "reward": reward}
