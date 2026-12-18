# Sprint evaluation and telemetry

Runs any sprint policy (61 observations in, 14 actions out, ONNX) through the Arena's own simulator
over 100 seeds, records every control step, and compares two policies on the same seeds.

## The dashboard

Double-click `dashboard.cmd` at the repo's root. It opens http://localhost:8501 in your browser: pick two
checkpoints, press **Evaluate and compare** if one is new (about a minute each, once), and the plots and
numbers appear. It lists every sprint checkpoint the workshop has exported
(`logs/rsl_rl/sprint_2m/*/workshop/model_*.onnx`). Close its window to stop it.

**Reward and training settings**, above the results, shows what each picked checkpoint was trained
with: every reward term with its weight, settings and what its function does (`recipe.ABOUT` for
functions whose docstring, in mjlab or mjlab-microduck, is wrong or vague; the docstring otherwise),
then PPO, networks, commands, terminations, curriculum and domain randomization, with **Changed**
marking what differs between the two runs. It reads the run's `params/env.yaml` and
`params/agent.yaml`, which training writes when it
starts, so it is that run's recipe even after `env.py` has moved on, and new reward terms appear on
their own. A run folder without `params/` (a bare copied checkpoint) has no recipe to show.

Streamlit is not in `pyproject.toml`, because the Arena's recipe must stay as it is. `dashboard.cmd`
installs it when it is missing, for example after a `uv sync` removed it.

## The command line

For any other ONNX file, a fixed command or another number of seeds:

```bash
uv run --no-sync python -m microduck_challenges.evaluation run logs/rsl_rl/sprint_2m/<run>/workshop/model_1900.onnx
uv run --no-sync python -m microduck_challenges.evaluation compare <name A> <name B>
```

`run` prints the name it saved under. Useful flags: `--vx 0.8` fixes the command, `--seeds 20` is a
quick look, `--name` picks the name. Evaluating again under the same name overwrites the old result.

## How a policy is tested

1. The Arena's own evaluation (its speed sweep, seeds 1-5) picks the policy's best command and gives
   the Arena score. If the workshop already ran it on this Arena version, its result is reused.
   `--vx` skips this.
2. The policy runs at that command on seeds 101-200. These are held out: the command was not chosen
   on them, so they do not flatter it.
3. Each seed sets the starting joint angles (±0.01 rad), the heading (±2°) and the servo delays.
   Every policy meets the same ones. By default only the command differs between policies, as in the
   Arena; pass the same `--vx` to both to hold that fixed too.

## What it writes, under `logs/evaluation/` (git-ignored)

| File | Holds |
|---|---|
| `<name>/summary.json` | Policy hash, command, versions, success rate, each metric's mean, SD and percentiles |
| `<name>/episodes.csv` | One row per seed |
| `<name>/telemetry.npz` | One row per 20 ms control step, all seeds end to end |
| `compare/<A>_vs_<B>/` | `report.txt`, `comparison.json`, and four plots: sprint times, profiles down the lane, stability, joint effort |

Telemetry fields, each with a row per step: `seed`, `t`, `trunk_pos`, `trunk_quat` (w, x, y, z),
`trunk_lin_vel` (world frame), `trunk_ang_vel` (trunk frame), `projected_gravity`, `joint_pos`,
`joint_vel`, `joint_torque`, `action`, `foot_force` (left, right, N), `wall_contact`. Joints are in
`arena.constants.JOINT_NAMES` order. `action` is what the policy asked for during the step; the rest
is the state after it. Rows with `t <= 0` are the untimed 0.5 s settle, left out of every metric.

```python
from pathlib import Path
from microduck_challenges.evaluation.store import load

result = load(Path("logs/evaluation/speed3-warm_model_1900"))
for episode, run in result.runs():
    print(episode["seed"], episode["time_s"], run["joint_torque"].max())
```

## Reading the numbers

- **B - A [95% CI]** is the paired difference over seeds. `*` means the interval excludes 0: a real
  difference between these two policies, not necessarily a large one. With 14 metrics, an odd
  borderline `*` is expected by chance.
- It says nothing about the **training recipe**. One training run is one sample: to claim a reward
  change helped, train each version with several `--agent.seed` values and compare those.
- Success saturates at 100% for good sprint policies, because the Arena's perturbations are small.
- A fallen run's stability metrics include the fall.
- The simulation steps at 200 Hz and telemetry samples it at 50 Hz, so a wall touch or torque spike
  shorter than 20 ms can be missed.
- The board's time is still the Space's. Use `arena score` to predict an entry, this to explain it.

## How it works

`record.py` temporarily swaps the Arena's simulation class for a subclass that also saves the state,
so physics, control loop and referee are the Arena's. It relies on a private class (`runner._Sim`):
if an Arena upgrade moves it, `tests/test_evaluation.py` fails. `metrics.py` holds the metrics and
statistics, `store.py` the files, `plots.py` the figures, `recipe.py` reads a run's training
configuration. `evaluate.py` ties them together; `app.py`
(the dashboard) and `__main__.py` (the commands) sit on it.
