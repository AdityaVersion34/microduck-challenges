# Sprint training log

What changed in each run since the one before, newest first.

## Run 2: exponential lane penalty (prepared, not run yet)

Goal: keep the speed from run 1 while reducing sideways drift and wall contact.

- **Lane drift**: adds a symmetric penalty measured from the episode's spawn line.
  Zero on the line, about −0.15 at 25 cm, −0.53 at 35 cm, and capped at −1.0
  at the 40 cm virtual wall. No other rewards or PPO settings changed.
- **Warm start**: use run 1's checkpoint 1900 with `warm_start.py --keep-std`
  to preserve its per-joint exploration. Compare wall contact, finish rate, and
  sprint time against it, not training reward alone.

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
