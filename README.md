# Full-body humanoid learning to walk

I started this project in November 2026. I wanted to see if I could get a simulated humanoid to walk without explicitly programming how to take a step. I used MuJoCo for the physics and trained a neural network from scratch using PPO across eight parallel environments.

I could reward the humanoid for moving forward, but that still left it free to shuffle, slide or hop its way across the floor. I went through several versions of the reward function, experimenting with stride timing, arm swing and how much to penalize things like foot slippage.

What I learned about reward design is that even something as simple as speed depends on how you score it. In V8, I gave the agent a bigger bonus the faster it moved, up to 3 m/s. In V9, I changed the reward to peak at 1.2 m/s because I wanted a normal walking pace. In the run below, it averaged 1.19 m/s.

## Watch it walk

https://github.com/user-attachments/assets/1eead906-a19f-4eba-9f9a-185238082ba9

[Watch the MuJoCo recording (MP4)](https://github.com/user-attachments/assets/1eead906-a19f-4eba-9f9a-185238082ba9) · The humanoid walked 71.17 m in 60 seconds without falling in this evaluation (seed 10000).

It’s still **far from perfect**. I got the average speed almost exactly where I wanted it, but the gait still looks awkward at times. The video shows one run where it stayed upright for a minute. It starts on its feet, and if it falls, the simulation resets. I haven’t trained it to get back up on its own.

## Run it

### Background mode (Terminal can close)

```bash
bash run.sh background start                 # detached browser dashboard
bash run.sh background train --attempts 10000 # start training from the best eligible model
bash run.sh background status
bash run.sh background stop                  # save and stop training
```

Open http://127.0.0.1:8768 to view live graphs, start training, or press Stop.
The background dashboard owns the training process, so both survive closing
Terminal. The service writes to `runs/dashboard.log`; each training run has its
own log and checkpoints. If a foreground dashboard is already running, stop it
before starting background mode; an existing server is reused rather than replaced.

On macOS, dashboard-managed training uses `caffeinate -i` to prevent idle sleep
while it runs. This does **not** guarantee operation with the lid shut. Sleeping
pauses computation; shutdown or logout can end it. Supported closed-display use
requires an appropriate external-display/power/keyboard/mouse setup. For training
while the Mac is asleep or off, use a separate always-on machine or cloud server.
No system-wide sleep settings or automatic login services are installed.

**Start with the dashboard:** run `bash run.sh dashboard`, then open
[Humanoid Lab](http://127.0.0.1:8768). Choose **Number of attempts**, enter a budget,
and press **Start training**. By default, training automatically continues from
the saved model with the **highest evaluation reward across all runs**. It loads
that run's `best` model and matching normalization, rather than its most recent
model. The starting-point control shows the automatic choice; you can still
select **New brain · train from scratch** or a particular saved run. If no scored
checkpoint exists yet, the first run starts from scratch.
The graphs show reward, time upright, and evaluated forward distance. Press
**Stop** to save early, or **Render preview** to watch a saved policy in the browser.

One attempt is one episode ending in a fall or the 15-second limit. Eight bodies
practice in parallel, so up to seven extra attempts can finish together. Very
small budgets may end before the first neural-network update; use thousands of
attempts for meaningful training. The dashboard refreshes every two seconds.
Keep the dashboard terminal running while using it.

Open a terminal in this folder. The included launcher uses the Python environment
already installed in this workspace. If you move the project to another computer,
install Python 3.11 or newer, then run `bash run.sh setup` once. The tested version
is Python 3.12 on Apple Silicon; the exact installed packages are recorded in
`requirements-lock.txt`.

```bash
# Continue the best saved model: 3 million additional steps, eight environments.
bash run.sh train

# Explicitly start a new neural network.
bash run.sh train --from-scratch

# Open the interactive controls and live learning graphs.
bash run.sh dashboard
# Open http://127.0.0.1:8768

# Optional: detailed PPO metrics in TensorBoard.
bash run.sh tensorboard
# Open http://localhost:6006

# Render the best policy to humanoid.mp4 (or watch from the dashboard).
bash run.sh watch

# Export a video, or evaluate without opening a window.
bash run.sh record --video humanoid.mp4
bash run.sh evaluate --episodes 10 --report evaluation.json

# Compare with random motor actions, saved to humanoid.mp4.
bash run.sh watch --random
```

Training can take a long time on a personal computer. Three million steps is a
starting budget, not a promise of stable walking. Use the measured evaluation
distance and survival together, and inspect the video. A high score alone can
mean the humanoid has learned to stand still. Different seeds can learn different
gaits. CPU is intentional for this small neural network; `--parallel` optionally
runs physics in separate processes and may help on some computers.

The trainer saves on Ctrl+C. Resume into a fresh output directory:

```bash
bash run.sh train --resume runs/humanoid/latest --run runs/continued --steps 3000000
bash run.sh watch --checkpoint runs/continued/best
```

`--steps` is an **additional** budget, rounded up to a complete PPO rollout.
You can instead use `--attempts 10000`; this overrides the step budget.
Command-line training also defaults to the best scored checkpoint. `--resume`
overrides that choice; `--from-scratch` disables it. A fresh run directory is
automatically chosen when the default directory already contains a previous run.
Never point two trainers at the same output directory. Existing runs are protected
against accidental overwrites. A resumed model keeps its learned weights,
optimizer, step count, and normalization; it starts new simulated episodes, so
this is not an exact bit-for-bit continuation of the physics state.

For a short installation check (this will not learn to walk):

```bash
bash run.sh train --steps 8192 --envs 4 --rollout 256 --eval-every 4096 --eval-episodes 2 --run runs/quick-check
bash run.sh evaluate --checkpoint runs/quick-check/latest --episodes 2
bash run.sh record --checkpoint runs/quick-check/latest --video quick-check.mp4
```

## How it learns

### Motion safeguards (guarded-v1)

The stock model already has limited hinge joints, damping, inertia, collisions,
and bounded motor controls. Negative elbow joint coordinates describe the model's
reference pose; they do not directly mean anatomical backward bending.

`motion.py` adds a maximum control change of 0.04 per 15 ms step (a full motor
reversal takes at least 0.3 seconds). Attempts terminate with reward -10 if a
limited joint exceeds 20 rad/s, control-interval average acceleration exceeds
2,000 rad/s², or joint limits overshoot by more than 5 degrees. These are
engineering failure thresholds, not measured human biological limits. They detect
excessive motion after a control interval; they do not hard-clamp acceleration
or prevent every instantaneous collision spike. MuJoCo joint limits are soft.
The humanoid remains a simplified robot, without detailed muscles or articulated
ankles/wrists. It is not a validated anatomical model.

New training, evaluation and random baselines use these guards. Existing models
play back with their original physics. Automatic best-model selection now compares
only `guarded-v1` checkpoints, since old rewards are not comparable. For an explicit
transfer of old weights, select the old run manually; the new run uses the guards.
Until a guarded checkpoint exists, automatic training starts from scratch.

1. **Physics:** MuJoCo simulates gravity, collisions, joint movement, and floor contact.
2. **Observation:** Gymnasium supplies 348 body-state values, such as positions,
   velocities, and forces. Running normalization keeps their numerical scales manageable.
3. **Actor:** A neural network with two 256-unit hidden layers chooses 17 motor
   controls. During training it explores with state-dependent noise. Playback
   uses deterministic actions.
4. **Reward:** The standard environment rewards staying upright and forward
   velocity, and subtracts motor-effort and contact-force costs. Falling ends the
   episode; otherwise it lasts up to 1,000 control steps (15 simulated seconds).
5. **Critic:** A separate two-layer, 256-unit network estimates future rewards.
6. **PPO update:** After collecting experience from eight humanoids, PPO updates
   actor and critic in small batches. Its clipped objective limits how much the
   policy changes in one update. A KL-divergence threshold also stops an update
   early if the policy changes too much. The cycle repeats.

The controller acts every 0.015 simulated seconds. Training runs as fast as the
computer permits; recorded videos play at approximately real time.

## Project structure

```text
humanoid-walker/
  environment.py          Shared physics setup and checkpoint loading
  checkpoints.py          Automatic best-model selection across saved runs
  train.py                PPO training, evaluation, and paired checkpoint saving
  play.py                 MP4 export, random baseline, and evaluation
  rendering.py            Software previews of real simulated body geometry
  dashboard.py            Local server and training process controls
  dashboard.html          Live graphs, attempt budget, and browser video player
  run.sh                  Convenient launcher and environment setup
  requirements.txt        Direct dependencies
  requirements-lock.txt   Exact packages used for the tested installation
  runs/<run-name>/
    config.json           Run settings and seed
    episodes/             Raw training episode reward/length CSVs
    logs/                 PPO progress CSV and TensorBoard event files
    evaluations.csv       Evaluation reward, survival, distance, and elapsed time
    best/                 Highest evaluation-reward checkpoint in this run
    latest/               Policy saved at normal completion or interruption
    checkpoints/step_*/   Periodic policy snapshots
```

Each checkpoint contains `model.zip`, `normalize.pkl`, and `metadata.json`.
**Keep the model and normalization file together.** They are a matched pair.
Evaluation and playback freeze normalization statistics and use raw rewards, so
scores reflect the original task rather than the normalized training signal.
Load only checkpoints you trust: model and normalization files contain serialized
Python data.

## Reading results

- `reward`: original task reward averaged over evaluation episodes.
- `episode_steps`: how long it lasts before falling, capped at 1,000.
- `distance_m`: signed forward center-of-mass displacement in meters.
- `full_episode_fraction`: share of evaluation episodes that reach 1,000 steps.
- Playback reports also include speed and whether the episode hit the time limit.

`best` is selected by reward, so always compare distance and video as well.
Evaluation seeds are separate from training; use another `--seed` with `evaluate`
to check how the policy handles different initial poses. The simulator's reward
encourages forward locomotion, which can become running rather than slow walking.

## Rendering notes

Training, evaluation, dashboard previews, and MP4 export do not open native
graphics windows. Previews use Pillow to draw the actual MuJoCo body geometry
with a simple projected camera. They preserve the simulated motion but do not
have MuJoCo's OpenGL lighting or interactive camera controls.

The original OpenGL viewer crashed inside macOS window initialization in this
restricted session, producing “Python quit unexpectedly” alerts. The default
preview path now avoids that subsystem. Advanced users with desktop graphics
access can explicitly run `python play.py --native-window`; do not use that
option in a session without graphics access.

## Verified in this workspace

- Physics simulation and PPO updates run successfully on the CPU.
- An initial run reached 177,760 steps before being stopped and saved.
- A resumed dashboard run completed exactly 1,000 more attempts and reached
  238,816 total simulation steps. Its best three-episode evaluation averaged
  about 1.27 seconds upright and 0.50 meters forward. This is an early learning
  checkpoint, **not a reliably walking policy**.
- Attempt limits, manual Stop, resume, matching model/normalization reloads,
  frozen evaluation statistics, invalid-budget rejection, and MP4 generation
  were exercised successfully.
- The dashboard serves real chart data and previews over its local HTTP API.
  JavaScript syntax was checked; the in-app browser opening attempt stalled,
  so browser interaction/layout was not visually verified in this session.

## References

- [Gymnasium Humanoid physics, observations, actions, and reward](https://gymnasium.farama.org/environments/mujoco/humanoid/)
- [Stable-Baselines3 PPO](https://stable-baselines3.readthedocs.io/en/master/modules/ppo.html)
- [Observation and reward normalization](https://stable-baselines3.readthedocs.io/en/master/guide/vec_envs.html#vecnormalize)

### Ten-hour training run

Run `bash run.sh background train --hours 10`, or choose Time limit (hours) in the dashboard. Training stops at the next control step after the elapsed-time deadline, then evaluates and saves; a PPO update and final saving can add a few seconds. Sleep counts toward the deadline but does not perform training.

## Walking reward revision (walking-v2)

The old reward strongly favored staying alive. The revised reward gives 0.5 per
upright step and 4 times forward velocity, capped at 1.2 m/s. It subtracts lateral
drift, keeps effort/contact costs, and adds a fall penalty. A 0.5 landing bonus
requires alternating feet, at least 75 ms airborne, at least 8 cm of foot advance,
and body forward speed above 0.15 m/s. Wiggling legs alone earns no landing bonus.
The existing motion safeguards still apply.

When transferring an older checkpoint, the actor and observation normalization
are retained. The critic, optimizer, reward normalization, and exploration are
reset because the reward has changed. PPO uses a smaller learning rate (0.0001)
and larger minibatches. Evaluations now use repeatable seeds; compare policies
using distance and survival on additional held-out seeds, not old versus new
reward totals. Automatic checkpoint selection compares only walking-v2 models.
Older checkpoints retain their original environment during playback.

`walking.py` implements the new reward; `motion.py` implements the unchanged
motion safeguards. A trained model still needs observed evaluation before it
can be described as a reliable walker.

### Measured walking-v2 pilot

After 253,952 new training steps, 20 held-out reset seeds starting at 20000 gave
0.873 m mean forward distance, versus 0.461 m for the previous guarded-v1 best.
Mean survival declined from 1.87 s to 1.42 s. This is a forward-motion improvement
with a balance regression, not a solved walking task. See
`runs/walking-v2-pilot/comparison.json` and `heldout.json`. A further 500,000-step
continuation was launched through the dashboard; its outcome is not included in
these numbers.

## Alternating-leg revision (alternating-v3)

The policy now receives an explicit next-foot target plus contact and gait state
(359 observations total). A successful step earns 10 points only if the expected
foot spent at least 75 ms airborne, was supported by the other foot for at least
45 ms, advanced at least 8 cm, and landed at least 4 cm ahead of that foot while
the body moved forward. The target then switches. Repeated same-foot steps do
not advance the sequence. Both feet hopping together do not qualify.

Each phase also offers up to 3 points for new forward swing progress while the
other foot supports the body. Retracing the same swing does not re-earn points.
Forward-speed reward is reduced to make the step sequence matter more. All motion
guards remain enabled. These are training objectives, not a guarantee of a natural
or stable human gait. The dashboard can graph actual credited alternating steps.

Actor transfer pads the input layer with zero weights for new gait features,
retains existing observation scaling, and resets the critic/exploration. Old
walking-v2 checkpoints retain their original environment when played back.
Run `python -m unittest tests_gait` to check alternating turns, stationary/hopping
rejection, and the per-phase reward budget.

## Arm coordination (arm-sync-v4)

Arm coordination is a secondary objective: right-leg steps pair with left-arm
forward swing, and vice versa. Arm speeds are measured relative to torso motion,
so whole-body leaning or translation alone does not qualify. The swing bonus is
paid only with new credited leg swing progress (at most 0.75 per phase); the landing
pose bonus is at most 2, versus the existing 10-point landing reward. No leg
progress means no arm bonus. Extreme or overhead arm poses/speeds do not qualify.
These thresholds are reward-design choices, not measured human physiological limits.
The alternating-leg rules and motion safeguards are unchanged.

The observation count stays at 359. Existing actor weights and observation scaling
transfer; the critic, optimizer, reward normalization and exploration restart for
the new objective. Earlier checkpoints still play back using their original reward.
The evaluation CSV and dashboard now include `arm_synced_steps`, meaning credited
landings with the opposite arm ahead and same-side arm behind (pose score >=0.5).
This metric does not by itself prove a natural arm-swing trajectory.

Tests: `python -m unittest tests_gait tests_arm_sync` checks opposite pairing,
standing-wave rejection, bonus bounds, extreme-motion rejection and real physics.

## Relaxed arm posture (arm-posture-v5)

A soft cost discourages elbows folding beyond 100 degrees and hands held near or
above the shoulders. Flexion is measured geometrically from upper arm and forearm;
hand height is measured in the torso frame. The per-arm cost is capped at 0.4 per
control step. These are visual training preferences, not anatomical safety limits.
Normal bending is allowed; no joints are locked, and stepping/arm-sync rewards and
motion safeguards are unchanged. Both arms receive the same independent cost.
Old arm-sync-v4 checkpoints remain playable with their original reward.

## Speed priority and longer previews (speed-v7)

Training continues until a fall or motion-guard termination; there is no per-episode
training timer. New-profile evaluation and previews run up to 60 simulated seconds
(4,000 control steps), replacing the 15-second evaluation cutoff. Older checkpoints
retain their original evaluation horizon to keep historical comparisons meaningful.
The speed objective rises from 2.5× forward velocity (capped at 2.5 m/s) to 4×
velocity (capped at 3 m/s), with the existing recent-stride gate retained. This is
an incentive, not a guaranteed speed. Alternation, arm posture, and physics guards
remain intact. Evaluation now reports mean forward speed in m/s in addition to
distance, survival, and coordinated steps. Reward scores across profiles are not
comparable. Longer trials cannot prevent an early fall.

## Speed and balanced arms (speed-balanced-arms-v8)

The forward-speed target reward increases from 4× to 5× velocity, capped at 3 m/s,
with the recent-alternating-step multiplier unchanged. This modifies incentives,
not motor strength or safeguards. The old coordination and right-only bonuses
are replaced, not stacked, with a symmetric arm reward. During genuine foot
progress, each arm is scored for moving opposite the same-side leg. Reward uses
half the average quality plus half the weaker arm's quality. Both arms correct
therefore score more than a single correct arm. A bad arm no longer eliminates
all learning signal for its partner. Extreme motion and high hands score zero
for the affected arm. There is no arm bonus without credited leg progress/landing.
The arm bonus remains capped at 8 per step phase (3 progress + 5 landing).

Left/right quality graphs range from 0 to 1 and are evaluated only during credited
leg swing progress. Zero with zero `arm_quality_samples` means no eligible progress,
not a measured arm failure. Existing posture penalties, unlimited training,
60-second evaluation/previews, eight physics workers and one PyTorch thread remain.
Earlier profiles retain their own rewards and horizons for playback.

## Natural-looking gait (natural-walking-v9)

The fast-forward reward is replaced by a smooth preference for 1.2 m/s, with no
standing-still bonus. Existing alternating steps, arm coordination, posture costs,
and motion safeguards remain. Soft bounded costs discourage excessive torso lean
(beyond a 10-degree allowance), rapid torso rotation, vertical bouncing, airborne
hopping and foot slip at floor contact points. These thresholds are engineering
style preferences, not validated human biomechanics. The humanoid still learns
motor actions; no joint trajectories are scripted and no joints are locked.

Quality graphs show torso lean, angular speed, foot slip and vertical motion.
Read them together with speed and endurance: lower motion alone could mean the
agent simply stopped walking. The simplified spherical feet and absence of detailed
muscles mean natural human motion is not guaranteed; reference-motion imitation
would be a separate larger change. Training remains unlimited per attempt,
evaluation/preview capped at 60 seconds, with eight worker processes.

## Interactive MuJoCo viewer

Run `bash run.sh viewer` to watch the best current-profile checkpoint in the real
MuJoCo 3D viewer. Use mouse dragging to orbit, the wheel to zoom, Space to pause,
and R to reset. The left arm is blue and the right arm orange. Closing this window
ends only playback; dashboard training continues independently. Playback uses a
saved policy, not live policy updates. To choose a specific checkpoint, append
`--checkpoint runs/RUN/best`. On macOS the launcher automatically uses `mjpython`.
