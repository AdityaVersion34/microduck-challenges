"""What one run's telemetry says, as numbers; and how two policies' numbers differ."""

import numpy as np
from arena.constants import CTRL_DT

SMOOTH_STEPS = 10  # 0.2 s: averages out the speed ripple of each footstep
BOOTSTRAP_SAMPLES = 10_000

# metric: (label, unit)
METRICS = {
    "arena_time_s": ("Sprint time, DNF = 50 s", "s"),
    "time_s": ("Sprint time, finishers only", "s"),
    "mean_speed": ("Mean forward speed", "m/s"),
    "peak_speed": ("Peak speed (0.2 s average)", "m/s"),
    "second_half_speed": ("Speed over the last metre", "m/s"),
    "max_tilt_deg": ("Largest trunk tilt", "deg"),
    "pitch_sd_deg": ("Pitch wobble (SD)", "deg"),
    "roll_sd_deg": ("Roll wobble (SD)", "deg"),
    "ang_vel_rms": ("Trunk angular velocity (RMS)", "rad/s"),
    "max_yaw_deg": ("Largest heading error", "deg"),
    "max_lateral_m": ("Largest distance from lane centre", "m"),
    "wall_contact_pct": ("Time touching a wall", "%"),
    "action_rate_rms": ("Action change per step (RMS)", "rad"),
    "mech_power_w": ("Mean absolute joint power", "W"),
}


def smooth(values: np.ndarray) -> np.ndarray:
    """Centred moving average, shrinking its window at both ends."""
    kernel = np.ones(min(SMOOTH_STEPS, len(values)))
    return np.convolve(values, kernel, "same") / np.convolve(np.ones(len(values)), kernel, "same")


def yaw(quat: np.ndarray) -> np.ndarray:
    w, x, y, z = quat.T
    return np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def pitch(gravity: np.ndarray) -> np.ndarray:
    """Radians, positive leaning forward."""
    return np.arctan2(gravity[:, 0], np.hypot(gravity[:, 1], gravity[:, 2]))


def roll(gravity: np.ndarray) -> np.ndarray:
    return np.arctan2(-gravity[:, 1], -gravity[:, 2])


def distance(telemetry: dict) -> np.ndarray:
    """Metres down the lane since the clock started, for every row with t >= 0."""
    x = telemetry["trunk_pos"][telemetry["t"] >= 0, 0]
    return x - x[0]


def _rms(values: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(values))))


def episode_metrics(outcome, telemetry: dict, length_m: float, time_limit_s: float) -> dict:
    """One row of episodes.csv. Only the timed part of the run counts. A run that fell is measured up
    to the moment it was called, so its stability numbers include the fall."""
    run = {key: value[telemetry["t"] > 0] for key, value in telemetry.items()}
    finished = outcome.status == "finish"

    second_half = np.nan
    if finished:
        travelled = np.maximum.accumulate(distance(telemetry))
        halfway_s = np.interp(length_m / 2, travelled, np.arange(len(travelled)) * CTRL_DT)
        second_half = (length_m / 2) / (outcome.time_s - halfway_s)

    # The last settle row's action is the one in force when the clock starts.
    actions = telemetry["action"][telemetry["t"] >= 0]
    gravity = run["projected_gravity"]
    return {
        "seed": outcome.seed,
        "status": outcome.status,
        "progress_m": outcome.progress_m,
        "arena_time_s": outcome.time_s if finished else time_limit_s,
        "time_s": outcome.time_s if finished else np.nan,
        "mean_speed": length_m / outcome.time_s if finished else outcome.progress_m / run["t"][-1],
        "peak_speed": float(smooth(run["trunk_lin_vel"][:, 0]).max()),
        "second_half_speed": second_half,
        "max_tilt_deg": float(np.degrees(np.arccos(np.clip(-gravity[:, 2], -1, 1))).max()),
        "pitch_sd_deg": float(np.degrees(pitch(gravity)).std()),
        "roll_sd_deg": float(np.degrees(np.unwrap(roll(gravity))).std()),
        "ang_vel_rms": _rms(np.linalg.norm(run["trunk_ang_vel"], axis=1)),
        "max_yaw_deg": float(np.degrees(np.abs(yaw(run["trunk_quat"]))).max()),
        "max_lateral_m": float(np.abs(run["trunk_pos"][:, 1]).max()),
        "wall_contact_pct": 100 * float(run["wall_contact"].mean()),
        "action_rate_rms": _rms(np.diff(actions, axis=0)),
        "mech_power_w": float(np.abs(run["joint_torque"] * run["joint_vel"]).sum(axis=1).mean()),
    }


def wilson(successes: int, n: int) -> tuple[float, float]:
    """95% interval for a success rate. Unlike mean +/- SD it stays honest at 0% and 100%."""
    z = 1.959964
    p = successes / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return max(0.0, float(centre - half)), min(1.0, float(centre + half))


def summarise(episodes: list[dict]) -> dict:
    """Success rate, and each metric's mean, SD and worst-case percentiles over the episodes."""
    finished = sum(e["status"] == "finish" for e in episodes)
    summary = {
        "episodes": len(episodes),
        "finished": finished,
        "success_rate": finished / len(episodes),
        "success_rate_ci95": wilson(finished, len(episodes)),
        "statuses": {s: sum(e["status"] == s for e in episodes) for s in sorted({e["status"] for e in episodes})},
        "metrics": {},
    }
    for key in METRICS:
        values = np.array([e[key] for e in episodes], dtype=float)
        values = values[np.isfinite(values)]
        if len(values):
            p5, median, p95 = np.percentile(values, [5, 50, 95])
            summary["metrics"][key] = {
                "n": len(values), "mean": float(values.mean()), "sd": float(values.std()),
                "p5": float(p5), "median": float(median), "p95": float(p95),
            }
    return summary


def paired_difference(a: np.ndarray, b: np.ndarray) -> dict | None:
    """Mean of B - A over the seeds where both have a value, with a 95% bootstrap interval.

    Paired by seed: both policies met the same start and the same servo delays.
    """
    diff = np.asarray(b, dtype=float) - np.asarray(a, dtype=float)
    diff = diff[np.isfinite(diff)]
    if len(diff) < 2:
        return None
    picks = np.random.default_rng(0).integers(0, len(diff), (BOOTSTRAP_SAMPLES, len(diff)))
    low, high = np.percentile(diff[picks].mean(axis=1), [2.5, 97.5])
    return {"n": len(diff), "mean": float(diff.mean()), "ci95": (float(low), float(high))}
