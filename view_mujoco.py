"""Watch a saved policy in MuJoCo's interactive native viewer."""
import argparse
from pathlib import Path
from queue import SimpleQueue
import time
import mujoco
import mujoco.viewer
import torch
from stable_baselines3 import PPO
from checkpoints import best_checkpoint
from environment import load_agent_env


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',type=Path)
    p.add_argument('--seed',type=int,default=20000)
    args=p.parse_args()
    if args.checkpoint is None:
        chosen=best_checkpoint(Path(__file__).resolve().parent/'runs')
        if not chosen:p.error('No compatible checkpoint yet; pass --checkpoint RUN/best')
        args.checkpoint=chosen['path']
    torch.set_num_threads(1)
    env=load_agent_env(args.checkpoint,seed=args.seed)
    agent=PPO.load(args.checkpoint/'model.zip',device='cpu')
    obs=env.reset();physics=env.envs[0].unwrapped
    # Color the actual rendered geometry; dynamics are unaffected.
    for i in range(physics.model.ngeom):
        name=mujoco.mj_id2name(physics.model,mujoco.mjtObj.mjOBJ_GEOM,i) or ''
        if any(part in name for part in ('uarm','larm','hand')):
            if name.startswith('left_'):physics.model.geom_rgba[i]=[.39,.82,1,1]
            elif name.startswith('right_'):physics.model.geom_rgba[i]=[1,.56,.40,1]
    keys=SimpleQueue();paused=False
    try:
        with mujoco.viewer.launch_passive(physics.model,physics.data,key_callback=keys.put,
                                          show_left_ui=True,show_right_ui=True) as viewer:
            with viewer.lock():
                viewer.cam.type=mujoco.mjtCamera.mjCAMERA_TRACKING
                viewer.cam.trackbodyid=mujoco.mj_name2id(physics.model,mujoco.mjtObj.mjOBJ_BODY,'torso')
                viewer.cam.distance=4
                viewer.cam.azimuth=125
                viewer.cam.elevation=-15
            print(f'Viewer ready: {args.checkpoint}\nSPACE: pause/resume | R: reset | mouse drag: orbit | wheel: zoom\nLeft arm blue; right arm orange. Close window to exit.',flush=True)
            while viewer.is_running():
                start=time.monotonic()
                while not keys.empty():
                    key=keys.get()
                    if key==32:paused=not paused
                    elif key in (82,114):
                        with viewer.lock():obs=env.reset()
                if not paused:
                    with viewer.lock():
                        action,_=agent.predict(obs,deterministic=True)
                        obs,_,_,_=env.step(action)
                viewer.sync()
                time.sleep(max(0,physics.dt-(time.monotonic()-start)))
    finally:env.close()


if __name__=='__main__':main()
