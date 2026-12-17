"""Comparison figures for two evaluations. A is always blue, B always orange."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from arena.actuator import FORCE_LIMIT
from arena.constants import JOINT_NAMES

from .metrics import METRICS, distance, pitch, smooth

COLORS = ("#2a78d6", "#eb6834")  # checked: colour-blind safe, 3:1 on white
INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"
STYLE = {
    "figure.facecolor": "white", "font.size": 10, "text.color": INK,
    "axes.edgecolor": GRID, "axes.labelcolor": MUTED, "axes.titlesize": 11, "axes.titlelocation": "left",
    "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "xtick.color": MUTED, "ytick.color": MUTED, "lines.linewidth": 2, "legend.frameon": False,
}
STABILITY = ("max_tilt_deg", "pitch_sd_deg", "roll_sd_deg", "ang_vel_rms",
             "max_yaw_deg", "max_lateral_m", "wall_contact_pct", "action_rate_rms")


def _finish(fig, path: Path, title: str, handles, labels) -> Path:
    """Title, then the legend under it, at a fixed height whatever the figure's size."""
    height = fig.get_figheight()
    fig.suptitle(title, x=0.01, y=1 - 0.08 / height, ha="left", va="top", fontsize=13, fontweight="bold")
    fig.legend(handles, labels, loc="upper left", bbox_to_anchor=(0.0, 1 - 0.32 / height))
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.8 / height))
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def _reference(ax, value: float, label: str) -> None:
    ax.axhline(value, color=MUTED, linewidth=1.5, linestyle=(0, (4, 2.7)), zorder=1)
    ax.annotate(label, (1, value), xycoords=("axes fraction", "data"), xytext=(0, 3),
                textcoords="offset points", ha="right", color=MUTED, fontsize=9)


def sprint_times(results, labels, path: Path) -> Path:
    """Share of all runs finished by each time: left is faster, steep is consistent, and a curve
    that stops short of 100% never finished the rest."""
    fig, ax = plt.subplots(figsize=(8, 4.8))
    finishes = [np.sort(r.column("time_s")[np.isfinite(r.column("time_s"))]) for r in results]
    every = np.concatenate(finishes)
    pad = 0.05 * np.ptp(every) + 0.05 if len(every) else 1.0
    left, right = (every.min() - pad, every.max() + pad) if len(every) else (0.0, 1.0)
    handles = []
    for times, result, color in zip(finishes, results, COLORS):
        share = 100 * np.arange(len(times) + 1) / len(result.episodes)
        handles += ax.step(np.r_[left, times, right], np.r_[share, share[-1]], where="post", color=color)
    ax.set(xlim=(left, right), ylim=(0, 103), xlabel="Sprint time (s)", ylabel="Runs finished by then (%)")
    return _finish(fig, path, "Sprint time", handles, labels)


def _by_distance(result, value, grid: np.ndarray) -> np.ndarray:
    """(episodes, grid): `value` of each run where it first reached each distance; NaN past its end."""
    rows = []
    for _, run in result.runs():
        reached = np.maximum.accumulate(distance(run))
        timed = {k: v[run["t"] >= 0] for k, v in run.items()}
        rows.append(np.interp(grid, reached, value(timed), right=np.nan))
    return np.array(rows)


def profiles(results, labels, path: Path, length_m: float, wall_m: float) -> Path:
    """How a run unfolds down the lane: the median run, and the band holding 80% of them."""
    panels = (
        ("Forward speed, 0.2 s average (m/s)", lambda r: smooth(r["trunk_lin_vel"][:, 0])),
        ("Sideways position, + is left (m)", lambda r: r["trunk_pos"][:, 1]),
        ("Trunk pitch, 0.2 s average, + is forward (deg)",
         lambda r: smooth(np.degrees(pitch(r["projected_gravity"])))),
    )
    grid = np.linspace(0, length_m - 0.02, 150)  # the last frame can fall just short of the line
    fig, axes = plt.subplots(3, 1, figsize=(8, 9), sharex=True)
    for ax, (title, value) in zip(axes, panels):
        handles = []
        for result, color in zip(results, COLORS):
            curves = _by_distance(result, value, grid)
            kept = np.isfinite(curves).sum(axis=0) >= max(1, len(curves) / 10)  # too few runs: no median
            if not kept.any():
                handles += ax.plot([], [], color=color)
                continue
            low, mid, high = np.nanpercentile(curves[:, kept], [10, 50, 90], axis=0)
            ax.fill_between(grid[kept], low, high, color=color, alpha=0.15, linewidth=0)
            handles += ax.plot(grid[kept], mid, color=color)
        ax.set_title(title)
    axes[1].set_ylim(-wall_m * 1.15, wall_m * 1.15)
    _reference(axes[1], wall_m, f"left wall, {wall_m:g} m")
    _reference(axes[1], -wall_m, f"right wall, {-wall_m:g} m")
    axes[-1].set(xlabel="Distance down the lane (m)", xlim=(0, length_m))
    return _finish(fig, path, "Down the lane: median run and middle 80%", handles, labels)


def stability(results, labels, path: Path) -> Path:
    """Every run as a dot, the median as a bar: one panel per metric, each on its own scale."""
    fig, axes = plt.subplots(2, 4, figsize=(12, 6.5))
    jitter = np.random.default_rng(0)
    for ax, key in zip(axes.flat, STABILITY):
        handles = []
        for x, (result, color) in enumerate(zip(results, COLORS)):
            values = result.column(key)
            handles.append(ax.scatter(x + jitter.uniform(-0.2, 0.2, len(values)), values, s=14,
                                      color=color, alpha=0.45, linewidths=0))
            ax.hlines(np.nanmedian(values), x - 0.32, x + 0.32, color=INK, linewidth=2)
        label, unit = METRICS[key]
        ax.set_title(f"{label}\n({unit})", fontsize=9.5)
        ax.set(xticks=(0, 1), xticklabels=("A", "B"), xlim=(-0.6, 1.6))
        top = max(np.nanmax(r.column(key)) for r in results)
        ax.set_ylim(0, 1.08 * top or 1)
        ax.grid(axis="x", visible=False)
    return _finish(fig, path, "Stability: each dot is one run, the black bar is the median; lower is steadier",
                   handles, labels)


def joints(results, labels, path: Path) -> Path:
    """How hard and how fast each joint works, over the timed part of every run."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.6), sharey=True)
    y = np.arange(len(JOINT_NAMES))[::-1]
    panels = (("joint_torque", f"RMS torque (N·m); the servo's limit is {FORCE_LIMIT:.2f}"),
              ("joint_vel", "RMS velocity (rad/s)"))
    for ax, (key, title) in zip(axes, panels):
        rms = [np.sqrt(np.mean(np.square(r.telemetry[key][r.telemetry["t"] > 0]), axis=0)) for r in results]
        ax.hlines(y, np.minimum(*rms), np.maximum(*rms), color=GRID, linewidth=3, zorder=1)
        handles = [ax.scatter(v, y, s=60, color=c, edgecolors="white", linewidths=1.2, zorder=2)
                   for v, c in zip(rms, COLORS)]
        ax.set_title(title)
        ax.set_xlim(left=0)
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(y, [n.replace("_", " ") for n in JOINT_NAMES])
    return _finish(fig, path, "Joint effort", handles, labels)


def draw_all(a, b, folder: Path, plot_format: str) -> list[Path]:
    results = (a, b)
    labels = [f"{side}: {r.name} at {r.meta['command_vx']:.2f} m/s command ({r.summary['finished']}/"
              f"{r.summary['episodes']} finished)" for side, r in zip("AB", results)]
    with plt.rc_context(STYLE):
        return [
            sprint_times(results, labels, folder / f"sprint_times.{plot_format}"),
            profiles(results, labels, folder / f"profiles.{plot_format}", a.meta["length_m"], a.meta["width_m"] / 2),
            stability(results, labels, folder / f"stability.{plot_format}"),
            joints(results, labels, folder / f"joints.{plot_format}"),
        ]
