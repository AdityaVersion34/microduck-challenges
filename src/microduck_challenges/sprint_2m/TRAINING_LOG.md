# Sprint training log

What changed in each run since the one before, newest first.

## Run 4: 3× forward speed reward

Hypothesis: paying more for actual forward speed lets PPO find a faster gait
without prescribing cadence or giving up reliable finishes.

- **Baseline**: run 2 (`speed3-from-1900`), checkpoint 1750, warm-started with `--keep-std`.
- **Only change from run 2**: forward speed reward weight 4.5 → 13.5; still linear up to 3 m/s.
  This restores run 2's airtime weight of 3.0 and standing-env curriculum after `speed4`.
- **Compare**: best Arena checkpoint against 2.511 s (5/5), plus speed and finishes on
  the same 100 held-out seeds at `vx=1.00` m/s.

## Run 3: `speed4` (lower airtime reward, no standing envs)

Goal: break the ~0.9 m/s speed plateau of run 2. Swing time sat at 0.24–0.26 s in
every policy so far: the air_time window (0.125–0.300 s) pays most for slow swings.

- **Air time**: `step_reward` 3.0 → 1.0.
- **Standing envs**: removed (were 2% → 25% by iter 2000). The Arena never commands
  a stop, and `forward_speed` paid those envs for moving anyway. Combined with the
  air-time change on purpose: a gain cannot be attributed to one of them alone.
- **Unchanged**: `lane_drift` (it cut run 2's yaw and wall contact), all other rewards.
- **Warm start**: run 2's checkpoint 1750 with `warm_start.py --keep-std`, 2000 iterations.
- **Result**: checkpoint 1999 scored 2.939 s, 5/5 at a 1.15 m/s command. The checkpoint we
  started from scored 2.511 s, 5/5 at 1.00 m/s. Keep run 2's checkpoint 1750 as the baseline.

Held-out gait check: run 2 checkpoint 1750 vs. `speed4` checkpoint 1999, on the same 100
seeds (both 100/100 finishes), each at its own best Arena command:

| Mean | Run 2, 1750 | `speed4`, 1999 |
|---|---:|---:|
| Cadence (both feet, steps/s) | 4.92 | 4.73 |
| Forward distance per footstep (cm) | 16.2 | 14.4 |
| Mean forward speed (m/s) | 0.798 | 0.677 |
| Finish time (s) | 2.505 | 2.955 |

`speed4` took shorter steps at a lower cadence on all 100 seeds. It was already slower in
the first half-meter (0.68 vs. 0.78 m/s) and stayed slower in every half-meter split. The
bigger loss was distance per footstep, not a late fade. This comparison doesn't isolate
the effect of either training change or hold the evaluation command fixed.

Source: `logs/evaluation/{speed3-from-1900_model_1750,speed4_model_1999}/telemetry.npz`.
Count timed touchdowns from each foot's force crossing 1 N after at least two unloaded
samples; cadence is the inverse mean time between consecutive touchdowns, and distance
per step is mean forward trunk displacement between those touchdowns. Using 0.1 or 2 N
instead gave the same aggregates. No new rollouts were run.

## Run 2: `speed3-from-1900` (exponential lane penalty)

Goal: keep the speed from run 1 while reducing sideways drift and wall contact.

- **Lane drift**: adds a symmetric penalty measured from the episode's spawn line.
  Zero on the line, about −0.15 at 25 cm, −0.53 at 35 cm, and capped at −1.0
  at the 40 cm virtual wall. No other rewards or PPO settings changed.
- **Warm start**: use run 1's checkpoint 1900 with `warm_start.py --keep-std`
  to preserve its per-joint exploration. Compare wall contact, finish rate, and
  sprint time against it, not training reward alone.

Result: checkpoint 1750 scored 2.511 s, 5/5 at 1.00 m/s (entered on the Arena: 2.511 s).
Held-out: max yaw 12.2° → 4.4°, wall contact 0.22% → 0 vs run 1's checkpoint 1900.
Speed plateaued at ~0.8 m/s mean, 0.9 m/s peak.

## Run 1: `speed3-warm`

Goal: run much faster than the Arena's commanded speeds. First target: under 2 s.

- **Speed reward**: pays for raw forward speed, linear up to 3 m/s, instead of matching the
  commanded speed. Weight 2.0 → 4.5.
- **Head pose**: matters much less (weight 2.0 → 0.5), and the head-droop penalty is gone. The race
  doesn't score the head.
- **Jerky actions**: the penalty stays weak for the whole run instead of getting stricter, so it
  doesn't punish exploration.
- **Warm start**: begins from run 0's checkpoint 999 instead of from scratch, with exploration noise
  (action SD) raised from about 0.225 to 0.5.
- **Checkpoints**: saved every 50 iterations instead of 250.
- **Unchanged**: network architecture and all other rewards.

Result: checkpoint 1900 scored 2.640 s locally, 5/5 at a 1.00 m/s command,
and finished 100/100 held-out trials.

## Run 0: `comin-4-dat-a55-mk0`

Baseline: the stock sprint recipe, from scratch, 1000 iterations.

Result: 4.80 s, 5/5 finishes at 0.55 m/s (checkpoint 999, scored locally).
