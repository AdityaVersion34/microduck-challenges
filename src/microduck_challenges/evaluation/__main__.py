"""Evaluate a sprint policy over many seeds with full telemetry, or compare two evaluations.

    python -m microduck_challenges.evaluation run policy.onnx [--name N] [--vx V] [--seeds 100]
    python -m microduck_challenges.evaluation compare <name A> <name B>
"""

import argparse
import json
import re
import sys
from importlib.metadata import version
from pathlib import Path

import numpy as np
from arena.constants import RUNNER_VERSION
from arena.course import compile_course
from arena.evaluate import evaluate as arena_evaluate
from arena.manifest import load_event
from arena.policy import PolicyError, load_policy

from .metrics import METRICS, episode_metrics, paired_difference, summarise
from .record import run_recorded
from .store import Result, load, save

EVENT = "sprint-2m"
OUT = Path("logs/evaluation")  # git-ignored, like every log
# The Arena picks the command on seeds 1-5. Testing on other seeds keeps that choice from
# flattering the result.
FIRST_SEED = 101
# What two evaluations must share to be compared. The command is not here: the Arena lets each
# policy race at its own best one.
CONDITIONS = ("event", "seeds", "runner_version", "versions")


def default_name(path: Path) -> str:
    """.../2026-12-11_20-29-57_speed3-warm/workshop/model_1900.onnx -> speed3-warm_model_1900"""
    folder = path.resolve().parent
    if folder.name == "workshop":
        folder = folder.parent
    return re.sub(r"^\d{4}-\d\d-\d\d_\d\d-\d\d-\d\d_", "", folder.name) + "_" + path.stem


def evaluate(path: Path, name: str, vx: float | None, seeds: range) -> Result:
    manifest = load_event(EVENT)
    policy = load_policy(path)
    arena = None
    if vx is None:
        print("finding the policy's best command with the Arena's own sweep...", flush=True)
        scored = arena_evaluate(manifest, policy)
        vx = scored.command_vx
        arena = {"score": scored.score, "seeds_finished": scored.seeds_finished}
        print(f"Arena score {scored.score:.3f} s, {scored.seeds_finished}/{len(manifest.seeds)} at {vx:.2f} m/s")

    model = compile_course(manifest)
    episodes, parts = [], []
    for k, seed in enumerate(seeds, 1):
        outcome, telemetry = run_recorded(manifest, policy, seed, model, manifest.command_at(vx))
        episodes.append(episode_metrics(outcome, telemetry, manifest.course.length_m, manifest.time_limit_s))
        telemetry["seed"] = np.full(len(telemetry["t"]), seed)
        parts.append(telemetry)
        if k % 25 == 0:
            print(f"{k}/{len(seeds)} runs", flush=True)

    meta = {
        "name": name, "policy": str(path), "sha256": policy.sha256, "command_vx": vx, "arena": arena,
        "event": EVENT, "seeds": list(seeds), "runner_version": RUNNER_VERSION,
        "versions": {p: version(p) for p in ("microduck-arena", "mujoco", "onnxruntime", "numpy")},
        "length_m": manifest.course.length_m, "width_m": manifest.course.width_m,
    }
    telemetry = {key: np.concatenate([p[key] for p in parts]) for key in parts[0]}
    return Result(meta, summarise(episodes), episodes, telemetry)


def success_line(result: Result) -> str:
    s = result.summary
    low, high = s["success_rate_ci95"]
    ended = ", ".join(f"{n} {status}" for status, n in s["statuses"].items())
    return (f"{result.name} at {result.meta['command_vx']:.2f} m/s: success {100 * s['success_rate']:.0f}% "
            f"(95% CI {100 * low:.0f}-{100 * high:.0f}%) - {ended}")


def run_report(result: Result) -> str:
    lines = [success_line(result), f"{'':42}{'mean':>9}{'SD':>9}{'p5':>9}{'p95':>9}"]
    for key, (label, unit) in METRICS.items():
        if m := result.summary["metrics"].get(key):
            lines.append(f"{f'{label} ({unit})':42}" + "".join(f"{m[c]:9.3f}" for c in ("mean", "sd", "p5", "p95")))
    return "\n".join(lines)


def check_comparable(a: Result, b: Result) -> None:
    differ = [key for key in CONDITIONS if a.meta[key] != b.meta[key]]
    if differ:
        raise ValueError(f"{a.name} and {b.name} were not run under the same conditions "
                         f"({', '.join(differ)} differ): evaluate both again")


def differences(a: Result, b: Result) -> dict:
    return {key: d for key in METRICS if (d := paired_difference(a.column(key), b.column(key)))}


def compare_report(a: Result, b: Result, diffs: dict) -> str:
    lines = [f"A = {success_line(a)}", f"B = {success_line(b)}",
             f"{'mean ± SD':42}{'A':>17}{'B':>17}   B - A [95% CI], paired by seed"]
    for key, d in diffs.items():
        label, unit = METRICS[key]
        cells = [f"{m['mean']:.3f} ± {m['sd']:.3f}" for m in (r.summary["metrics"][key] for r in (a, b))]
        low, high = d["ci95"]
        clear = "" if low <= 0 <= high else " *"
        lines.append(f"{f'{label} ({unit})':42}{cells[0]:>17}{cells[1]:>17}   "
                     f"{d['mean']:+.3f} [{low:+.3f}, {high:+.3f}]{clear}")
    lines.append("* the interval excludes 0. It covers evaluation seeds only, not retraining with another seed.")
    return "\n".join(lines)


def main(argv=None) -> int:
    for stream in (sys.stdout, sys.stderr):  # a Windows pipe defaults to cp1252
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(prog="python -m microduck_challenges.evaluation", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=OUT, help="where evaluations live (default: %(default)s)")
    commands = parser.add_subparsers(dest="action", required=True)
    run = commands.add_parser("run", help="evaluate one ONNX policy")
    run.add_argument("policy", type=Path)
    run.add_argument("--name", help="folder to save under (default: from the run and checkpoint)")
    run.add_argument("--vx", type=float, help="command this speed instead of the Arena sweep's best")
    run.add_argument("--seeds", type=int, default=100, help="how many, from 101 up (default: %(default)s)")
    compare = commands.add_parser("compare", help="compare two saved evaluations")
    compare.add_argument("a")
    compare.add_argument("b")
    args = parser.parse_args(argv)

    try:
        if args.action == "run":
            if args.seeds < 1:
                parser.error("--seeds must be at least 1")
            name = args.name or default_name(args.policy)
            result = evaluate(args.policy, name, args.vx, range(FIRST_SEED, FIRST_SEED + args.seeds))
            save(result, args.out / name)
            print(run_report(result))
            print(f"saved to {args.out / name}")
        else:
            a, b = load(args.out / args.a), load(args.out / args.b)
            check_comparable(a, b)
            from .plots import draw_all

            folder = args.out / "compare" / f"{a.name}_vs_{b.name}"
            folder.mkdir(parents=True, exist_ok=True)
            diffs = differences(a, b)
            report = compare_report(a, b, diffs)
            (folder / "report.txt").write_text(report + "\n", encoding="utf-8")
            (folder / "comparison.json").write_text(
                json.dumps({"a": a.meta, "b": b.meta, "b_minus_a": diffs}, indent=1), encoding="utf-8")
            draw_all(a, b, folder)
            print(report)
            print(f"plots saved to {folder}")
    except (PolicyError, ValueError, FileNotFoundError) as exc:
        print(exc, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
