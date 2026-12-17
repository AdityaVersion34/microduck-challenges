"""Find sprint policies, evaluate one, compare two. The command line and the dashboard both sit on this."""

import hashlib
import json
import re
import threading
from collections import Counter
from importlib.metadata import version
from pathlib import Path
from typing import Literal

import numpy as np
from arena.constants import RUNNER_VERSION
from arena.course import compile_course
from arena.evaluate import evaluate as arena_evaluate
from arena.manifest import load_event
from arena.policy import load_policy

from .metrics import METRICS, episode_metrics, paired_difference, summarise
from .record import run_recorded
from .store import Result, load, save

EVENT = "sprint-2m"
RUNS = Path("logs/rsl_rl/sprint_2m")
OUT = Path("logs/evaluation")  # git-ignored, like every log
# The Arena picks the command on seeds 1-5. Testing on other seeds keeps that choice from
# flattering the result.
FIRST_SEED = 101
SEEDS = 100
# What two evaluations must share to be compared. The command is not here: the Arena lets each
# policy race at its own best one.
CONDITIONS = ("event", "seeds", "runner_version", "versions")
# Recording swaps a class of the Arena's for the length of a run, and pyplot keeps global state:
# one job at a time, however many dashboard tabs are open.
_ONE_AT_A_TIME = threading.Lock()


def _run_folder(path: Path) -> str:
    folder = path.resolve().parent
    return (folder.parent if folder.name == "workshop" else folder).name


def default_name(path: Path) -> str:
    """.../2026-12-11_20-29-57_speed3-warm/workshop/model_1900.onnx -> speed3-warm_model_1900"""
    return re.sub(r"^\d{4}-\d\d-\d\d_\d\d-\d\d-\d\d_", "", _run_folder(path)) + "_" + path.stem


def checkpoints(runs: Path) -> dict[str, Path]:
    """Every checkpoint the workshop has exported, by evaluation name: newest run first, then latest
    checkpoint first. Two runs given the same name keep their dates, so neither hides the other."""
    paths = sorted(runs.glob("*/workshop/model_*.onnx"), reverse=True,
                   key=lambda p: (_run_folder(p), int(p.stem.removeprefix("model_"))))
    shared = Counter(map(default_name, paths))
    return {default_name(p) if shared[default_name(p)] == 1 else f"{_run_folder(p)}_{p.stem}": p for p in paths}


def workshop_score(path: Path) -> dict | None:
    """The Arena's evaluation of this checkpoint, if the workshop already ran it on this Arena version."""
    try:
        stored = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
        if stored["runner_version"] == RUNNER_VERSION:
            return {key: stored[key] for key in ("score", "seeds_finished", "command_vx")}
    except (OSError, ValueError, KeyError):
        pass  # never evaluated, or a failure the workshop recorded
    return None


def is_evaluated(name: str, path: Path, out: Path) -> bool:
    """Whether `out` holds an evaluation of this very file, not of an older one with its name."""
    try:
        meta = json.loads((out / name / "summary.json").read_text(encoding="utf-8"))["meta"]
    except (OSError, ValueError, KeyError):
        return False
    return meta["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()


def evaluate(path: Path, name: str, vx: float | None, seeds: range, report=lambda text, share: None) -> Result:
    """Run the policy on every seed. `report(text, share done)` is called as it goes."""
    manifest = load_event(EVENT)
    policy = load_policy(path)
    arena = None
    with _ONE_AT_A_TIME:
        if vx is None:
            arena = workshop_score(path)
            if arena is None:
                report("Finding its best command with the Arena's own sweep", 0.0)
                scored = arena_evaluate(manifest, policy)
                arena = {"score": scored.score, "seeds_finished": scored.seeds_finished,
                         "command_vx": scored.command_vx}
            vx = arena["command_vx"]

        model = compile_course(manifest)
        episodes, parts = [], []
        for k, seed in enumerate(seeds):
            report(f"Run {k + 1} of {len(seeds)} at {vx:.2f} m/s", k / len(seeds))
            outcome, telemetry = run_recorded(manifest, policy, seed, model, manifest.command_at(vx))
            episodes.append(episode_metrics(outcome, telemetry, manifest.course.length_m, manifest.time_limit_s))
            telemetry["seed"] = np.full(len(telemetry["t"]), seed)
            parts.append(telemetry)

    meta = {
        "name": name, "policy": str(path), "sha256": policy.sha256, "command_vx": vx, "arena": arena,
        "event": EVENT, "seeds": list(seeds), "runner_version": RUNNER_VERSION,
        "versions": {p: version(p) for p in ("microduck-arena", "mujoco", "onnxruntime", "numpy")},
        "length_m": manifest.course.length_m, "width_m": manifest.course.width_m,
    }
    telemetry = {key: np.concatenate([p[key] for p in parts]) for key in parts[0]}
    return Result(meta, summarise(episodes), episodes, telemetry)


def evaluate_and_save(path: Path, name: str, out: Path, vx: float | None = None,
                      seeds: int = SEEDS, report=lambda text, share: None) -> Result:
    result = evaluate(path, name, vx, range(FIRST_SEED, FIRST_SEED + seeds), report)
    save(result, out / name)
    return result


def check_comparable(a: Result, b: Result) -> None:
    differ = [key for key in CONDITIONS if a.meta[key] != b.meta[key]]
    if differ:
        raise ValueError(f"{a.name} and {b.name} were not run under the same conditions "
                         f"({', '.join(differ)} differ): evaluate both again")


def compare(a_name: str, b_name: str, out: Path, *,
            plot_format: Literal["png", "svg"] = "png") -> tuple[Result, Result, dict, Path]:
    """Both evaluations, B - A per metric, and the folder their plots and comparison.json are in."""
    from .plots import draw_all

    a, b = load(out / a_name), load(out / b_name)
    check_comparable(a, b)
    diffs = {key: d for key in METRICS if (d := paired_difference(a.column(key), b.column(key)))}
    folder = out / "compare" / f"{a_name}_vs_{b_name}"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "comparison.json").write_text(
        json.dumps({"a": a.meta, "b": b.meta, "b_minus_a": diffs}, indent=1), encoding="utf-8")
    with _ONE_AT_A_TIME:
        draw_all(a, b, folder, plot_format)
    return a, b, diffs, folder
