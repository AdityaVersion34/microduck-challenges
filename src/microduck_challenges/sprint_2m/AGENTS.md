# AGENTS.md: 2 m Sprint

You are helping a user train a Microduck policy for the Arena's **2 m Sprint** (event `sprint-2m`,
task `Mjlab-Sprint2m-MicroDuck`, this folder). The user may be new to reinforcement learning. Work so
that training stays:

- **simple**: the user decides the goal, the budget and what gets published; you do the mechanics;
- **transparent**: say what you change and why before each run, one commit per run, and report the
  Arena evaluator's numbers, never an impression from the curves;
- **efficient**: one change per run, a smoke test before any long run, every checkpoint judged,
  a failed run stopped instead of paid for.

Never launch a Hugging Face job, publish, enter the Arena or push without the user's explicit yes.

## The challenge

Walk 2 m on a flat lane as fast as possible. The rules, from `arena/events/sprint-2m.toml` in the
installed Arena:

- **Course**: flat lane, 2.0 m long, 0.8 m wide, walls 0.15 m high. Start from the `STAND` pose,
  0.5 s untimed settle, joints perturbed by ±0.01 rad, heading by ±2°.
- **Command**: the policy reads `[vx, 0, 0]`, constant for the whole run; head and body commands are
  zeros. It is never told its heading or its position in the lane.
- **Sweep**: every `vx` from 0.20 to 1.20 m/s in 0.05 steps is tried once (seed 1); the 3 fastest
  are re-run on seeds 1–5; the score is the best mean time over those 5 seeds.
- **Fall**: trunk tilted more than 60° (gravity z above −0.5) for 0.3 s. A fall, or no finish within
  **50 s**, counts 50 s. Four 10 s finishes and one fall score 18 s; five 12 s finishes score 12 s
  and rank higher. **Finish 5/5 first, then get faster.**

## The policy

61 observations → 14 joint position targets at 50 Hz, exported to ONNX (≤ 64 MiB); `publish`
checks the shape. The observations, as the Arena builds them: gyro (3), projected gravity (3), joint
positions from the default pose (14), joint velocities one control step old (14), last action (14),
then the 13 command numbers: twist (3), head (4), body (6). Joint order: left leg (hip_yaw,
hip_roll, hip_pitch, knee, ankle), neck_pitch, head_pitch, head_yaw, head_roll, right leg (same
order). The Arena simulates the same robot with the same BAM actuator model as training (MuJoCo,
implicitfast integrator, 10/20 contact solver). Every randomization of training takes its nominal
value there, except the servos' command delay, drawn as in training; there are no pushes and no
observation noise.

## Files

| File | What it holds | Change it? |
|---|---|---|
| `challenge.toml` `[params]` | The three knobs below | Yes, first. Keep each value within its `min`/`max` (the workshop refuses others) |
| `challenge.toml` `[recipe]` | `num_envs` 4096, `max_iterations` 3000, `seed` 1 | Yes, when agreed with the user |
| `env.py` | The whole environment: rewards, commands, domain randomization, curricula, terrain, `RL_CFG` (network, PPO, checkpoints every 250 iterations) | Yes, once the knobs are not enough |
| `rewards.py` | Does not exist yet: create it for a custom reward term, then add the term to `cfg.rewards` in `env.py` | Yes |
| `tasks.py`, `event`/`task`/`kind` in `challenge.toml` | Registration with mjlab and the Arena | No |

| Knob | Label | Default | Range | Sets in `env.py` |
|---|---|---|---|---|
| `forward_reward` | Forward speed | 13.5 | 0.5–13.5 | `track_linear_velocity` weight (actual forward speed, not command tracking) |
| `upright_reward` | Stay upright | 2.0 | 0.5–5.0 | `upright` weight |
| `step_reward` | Lift your feet | 3.0 | 0.0–6.0 | `air_time` weight |

Do not change, or the Arena cannot race the policy or the tests fail:

- the robot (`MICRODUCK_WALK_ROBOT_CFG`) and the 61-number observation layout: a command slot the
  task does not use keeps its tiny sampling range, never deleted;
- `experiment_name = "sprint_2m"` in `RL_CFG`: runs must land in `logs/rsl_rl/sprint_2m/`;
- the forward command range must keep covering the sweep (0.20–1.20), with no sideways or turning
  command; `heading_hold` and the critic's `heading_error` stay (see below);
- every domain randomization range must contain the nominal value the Arena simulates;
- `pyproject.toml`, `uv.lock` and the other challenges' folders.

The robot model and the reward functions (`microduck_mdp`) live in the `mjlab-microduck` package
and are not edited here. Its [AGENTS.md](https://github.com/pollen-robotics/microduck_rl/blob/develop/AGENTS.md)
holds the reward-design rules learned on this robot: read its "Reward design" section before
writing a reward term.

## Windows: CUDA workshop alongside an existing run

The Windows lockfile selects CPU Torch. A normal `uv run --group workshop workshop sprint-2m`
can replace a CUDA Torch installation in `.venv`. If a training run is using that environment,
leave it alone and set up the workshop separately.

If `logs\workshop-cuda.cmd` is already present, double-click it or run `.\logs\workshop-cuda.cmd`
from the repo root. It opens Sprint in the CUDA workshop environment and leaves the parent shell
unchanged. The launcher is local to this checkout, not tracked in Git.

To set up that environment from scratch, run these commands once in a dedicated PowerShell window
at the repo root:

```powershell
$env:UV_PROJECT_ENVIRONMENT = "logs/.venv-workshop-cuda"
uv sync --frozen --group workshop --no-install-package torch --no-install-package torchvision
uv pip install --python logs/.venv-workshop-cuda/Scripts/python.exe --no-deps --index-url https://download.pytorch.org/whl/cu128 "torch==2.9.1+cu128" "torchvision==0.24.1+cu128"
```

Without the launcher, set `UV_PROJECT_ENVIRONMENT` as above in each new workshop shell and start it with:

```powershell
uv run --no-sync workshop sprint-2m
```

Keep `--no-sync` on subsequent `uv run` commands in that shell so `uv` does not restore CPU Torch.
The workshop's subprocesses inherit the isolated environment, but the workshop still reads the
same training logs and checkpoints. Close any old workshop before switching. If the running job
is tight on VRAM, wait for it to finish before opening the CUDA workshop: checkpoint export can
use the GPU automatically, even though Arena scoring runs on CPU.

## Running a training

### Once per session

On Windows with CUDA Torch, use the isolated setup above instead of syncing the training `.venv`.

```bash
uv sync --group workshop
nvidia-smi              # an NVIDIA GPU here trains locally; otherwise Hugging Face Jobs
uv run hf auth whoami   # the account a job runs and bills under, and publish publishes to
```

Measure Pollen's reference on this machine: it is the bar, and its number tells you how far this
machine's scores sit from the Space's.

```bash
uv run hf download pollen-robotics/microduck-sprint-2m-reference policy.onnx --local-dir logs/reference/sprint-2m
uv run --group workshop arena score logs/reference/sprint-2m/policy.onnx --event sprint-2m
```

It scores 4.883 s, 5/5, at 0.55 m/s (checkpoint 1000 of the recipe as it stands in this folder).

Agree with the user before the first run:

- the goal: a first entry, beating the reference, a given place on the board;
- the budget: how many runs; local GPU, or Hugging Face Jobs (default hardware `l4x1`, $0.80 per
  hour, billed to their account, which needs a payment method; the 3000-iteration recipe takes
  about 1 to 2.5 hours);
- what you may launch without asking each time (by default: local runs you announce and start;
  each Hugging Face job asked for).

### Each run

1. **State the hypothesis** in one sentence: what you change, why, and what you expect to see.
2. **Change one thing**, a knob first. Combine changes only on purpose, and say so.
3. **Test**: `uv run --group workshop pytest --challenge sprint_2m`.
4. **Smoke test** (under a minute, also on a machine without a GPU):

   ```bash
   uv run train Mjlab-Sprint2m-MicroDuck --gpu-ids None --env.scene.num-envs 2 \
       --agent.max-iterations 2 --agent.logger tensorboard --agent.run-name smoke
   rm -rf logs/rsl_rl/sprint_2m/*_smoke
   ```

5. **Commit** the change, its message the hypothesis:
   `git add src/microduck_challenges/sprint_2m && git commit -m "<hypothesis>"`. `publish` writes
   that commit into the policy's recipe, and refuses a run started from uncommitted changes.
6. **Launch** in the background, the output in a log under `logs/` (git-ignored). `<name>` is short,
   unique, and says the change (`air4`, `heading-std03`):

   ```bash
   # local NVIDIA GPU
   uv run train Mjlab-Sprint2m-MicroDuck --env.scene.num-envs 4096 --agent.max-iterations 3000 \
       --agent.seed 1 --agent.logger tensorboard --agent.run-name <name> > logs/<name>.log 2>&1 &
   # Hugging Face Jobs: the same, plus
   #   --hf-jobs --no-wandb --namespace <user> --ckpt-repo <user>/mjlab-sprint2m-microduck-<name>
   ```

   A local run writes `logs/rsl_rl/sprint_2m/<YYYY-MM-DD_HH-MM-SS>_<name>/`: `model_<N>.pt` every
   250 iterations and the last one, TensorBoard events, `provenance.json`. A job uploads the same
   tree to its checkpoint repo. Its log prints `[job] id: <id>`. Killing the local process only
   detaches from the job: stop it with `uv run hf jobs cancel <id> --namespace <user>`.

### Following a run

- Progress: `grep -o "Learning iteration [0-9]*/[0-9]*" logs/<name>.log | tail -1`.
- A job's checkpoints and curves: `uv run hf download <user>/mjlab-sprint2m-microduck-<name> --local-dir logs/rsl_rl`
  (the repo mirrors `logs/rsl_rl/`); its state: `uv run hf jobs inspect <id> --namespace <user>`.
- Check once per checkpoint (every 250 iterations, several minutes apart), not more often.
- Curves (`Episode_Reward/<term>` is the weighted value; penalties must read ≤ 0):

  ```bash
  uv run python -c "
  import sys; from tensorboard.backend.event_processing.event_accumulator import EventAccumulator as E
  ea = E(sys.argv[1], size_guidance={'scalars': 0}).Reload()
  for tag in sys.argv[2:]: print(tag, [(e.step, round(e.value, 3)) for e in ea.Scalars(tag)][-8:])
  " logs/rsl_rl/sprint_2m/<run> Train/mean_episode_length Episode_Termination/fell_over Episode_Reward/track_linear_velocity
  ```

  Healthy: `Train/mean_episode_length` climbs toward 1000 (a full 20 s episode), `fell_over` drops
  toward 0, `track_linear_velocity` keeps growing. Warning signs: total reward rising while
  `track_linear_velocity` stays flat (the policy farms the other terms); a drop right at a curriculum
  stage (iterations 500, 750, 1000, 1250, 1500, 2000); `nan_state` terminations. A run that has
  collapsed and not recovered within about 500 iterations: tell the user and propose stopping it.

### Bringing back a Kaggle run

A run trained with a Kaggle notebook (`microduck-sprint-v<N>.ipynb`, see the README's "Train on
Kaggle") leaves its run folder in the notebook's output, next to the whole `.venv` and repo copy.
Download only the run folder, straight into place, with the run name the notebook trained under
(`--agent.run-name`, e.g. `speed4`):

```bash
kaggle kernels output xxbalrogxx/<notebook> -p . --page-size 200 \
    --file-pattern '^logs/rsl_rl/sprint_2m/[^/]+_<run-name>/(?!torchrunx/)'
```

The pattern is matched against each output file's full path. It keeps the checkpoints, the ONNX,
the TensorBoard events, `params/` (the dashboard reads the recipe there) and `git/`, and leaves out
the Kaggle runner logs, the warm-start copy and the `.venv`. `kaggle kernels files` is no help to
pick files: it lists bare file names without their folders. The command pages through every output
file, so it takes several minutes; a `429 Too Many Requests` means wait a minute and run it again.
It also writes the notebook's own log, `<notebook>.log`, to the repo root; git does not ignore it,
so delete it.

Kaggle does not write `provenance.json`, and the workshop only lists run folders that have one.
Write it into the run folder, filled from `params/agent.yaml` (`max_iterations`, `seed`,
`run_name`, `load_run`, `load_checkpoint`) and `git/microduck-challenges.diff` (the commit, and
`dirty` true if its `git diff` part is not empty); `started` is the folder's time stamp:

```json
{
  "task": "Mjlab-Sprint2m-MicroDuck",
  "command": ["train", "Mjlab-Sprint2m-MicroDuck", "--agent.max-iterations", "2000",
              "--agent.seed", "1", "--agent.logger", "tensorboard", "--agent.run-name", "<run-name>",
              "--agent.resume", "True", "--agent.load-run", "<load_run>",
              "--agent.load-checkpoint", "model_0.pt"],
  "seed": 1,
  "commit": "<full commit hash>",
  "branch": "main",
  "dirty": false,
  "started": "<YYYY-MM-DDTHH:MM:SS>",
  "note": "Kaggle run metadata reconstructed from the run directory name, params/agent.yaml and git/microduck-challenges.diff."
}
```

Check the workshop sees it, with every checkpoint:

```bash
uv run --no-sync --group workshop python -c "
from pathlib import Path; from arena.workshop.runs import find_runs
for r in find_runs(Path('.'), 'Mjlab-Sprint2m-MicroDuck')[:3]: print(r.id, len(r.checkpoints), r.checkpoints[-1])"
```

### Judging every checkpoint

The curves are not the score. Judge each checkpoint with the Arena's own evaluator:

- If the user has the workshop open, it finds every run under `logs/rsl_rl/`, yours included, and
  evaluates each checkpoint as it arrives. Use the isolated launch above on Windows with CUDA,
  or `uv run --group workshop workshop sprint-2m` otherwise. Read its
  results instead of evaluating again: `logs/rsl_rl/sprint_2m/<run>/workshop/model_<N>.json`
  (`score`, `seeds_finished`, `command_vx`). Its page also replays any checkpoint: the best way to
  show the user a run.
- Otherwise:

  ```bash
  run=logs/rsl_rl/sprint_2m/<run>
  for n in $(ls $run | sed -n 's/^model_\([0-9]*\)\.pt$/\1/p' | sort -n); do
    uv run publish --run $run --checkpoint $n --repo local/microduck-eval --dry-run --allow-dirty >/dev/null 2>&1 &&
    echo "checkpoint $n: $(uv run --group workshop arena score publish-eval/policy.onnx --event sprint-2m | grep -E '^(scored at|score )' | paste -sd' ' -)"
  done
  ```

  `--dry-run` exports exactly as the real publish (the observation normalizer baked in) into
  `publish-eval/`, and publishes nothing.

Pick by score: 5/5 finishes first, then the lowest time. The best checkpoint is often not the last.
Scores on this machine are indicative: only the Space times an entry, and simulations on different
CPU architectures drift apart after a few seconds. GPU training varies a lot from run to run: before
building on a surprising result, good or bad, run the same commit with another `--agent.seed`.

### Reporting

After each run, tell the user in a few lines:

```
run air4 (commit 1a2b3c4: air_time weight 3 → 4, to lift the feet higher at speed)
best: checkpoint 1750, 4.71 s, 5/5 at 0.60 m/s   (reference 4.89 s)
others: 1000 5.10 s 5/5 · 2000 7.90 s 4/5 · 2999 4.95 s 5/5
curves: fell_over 0.02, episode length 990 of 1000
next: <your proposal and why>
```

### Publishing, on the user's yes

Publishing makes the policy public on their Hugging Face account and enters it on the Arena, which
races it and prints its time and the page of its result:

```bash
uv run publish --run logs/rsl_rl/sprint_2m/<run> --checkpoint <N> --repo <user>/microduck-<name> --no-private --enter
```

`--no-private` because the Arena reads public repos only; add `--livery <colour>` for its colour.
For the policy's code link to open, push the commit to the user's fork first (`origin` must be their
fork, never `pollen-robotics`; the workshop's home sets that up).

## What is known about this challenge

- **Train what the Arena commands.** The forward command range is the event's sweep, straight ahead
  only. The source task trained up to 0.4 m/s, and its walker then peaked at exactly 0.40 m/s.
- **Walking straight is the hard part.** The policy is never told its heading. Without
  `heading_hold`, the first reference turned right at 3–8°/s from 0.35 m/s and walked into the right
  wall. `heading_hold` (the yaw angle against the spawn heading, weight 1.0, std 0.4) plus the
  critic-only `heading_error` brought the yaw drift under about 1°/s.
- **Refuted**: a `lane_hold` reward on the sideways distance from the spawn line (weight 1.0, std
  0.15 m) made the policy walk less instead of straighter (34.9 s). Do not retry it as is.
- **Where the reference loses time**: commanded at 0.7 m/s and above, it crab-walks (yaw about −3°)
  into the right wall and stalls at 1.97–1.99 m. Going faster than 0.55 m/s means fixing that
  sideways drift at speed.
- **Checkpoints differ a lot.** The reference run: checkpoint 1000 4.89 s, 1500 5.44 s, 2000 5.58 s,
  2500 5.08 s, 2750 14.65 s (4/5), 2999 5.08 s.
- **Match the Arena's physics.** A domain randomization term that adds something the Arena does not
  simulate trains a policy that fails there (it broke the roller's policies).
- **Head**: do not tighten `head_pose_tracking`'s std to fix the head droop; a tight std made the
  policy stop walking. The droop is priced by `head_pose_bias` instead.

## The competition

- The Arena is the Hugging Face Space
  [pollen-robotics/microduck-arena](https://huggingface.co/spaces/pollen-robotics/microduck-arena).
  The board ranks every entered policy by score, then by finishes, then by who got there first.
  Read it live:
  `curl -s https://pollen-robotics-microduck-arena.hf.space/api/events/sprint-2m/leaderboard`
  (each row: `user`, `policy_name`, `score`, `seeds_finished`, `command_vx`). Use it to tell the
  user what a place takes, never to promise one.
- Player points: +100 for a first publication in a challenge, +10 per publication (the first 3 per
  UTC day, all challenges together), +25 once per challenge for improving a personal best,
  +250/+150/+100 while holding first/second/third place. Podium points move with the rank; a
  withdrawn run loses its points.
- The challenge's page on the Arena has the same rules in plain words, and the **Train my own robot**
  button that opens the workshop.
