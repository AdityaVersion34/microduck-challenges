"""Evaluate a sprint policy over many seeds with full telemetry, or compare two evaluations.

    python -m microduck_challenges.evaluation run policy.onnx [--name N] [--vx V] [--seeds 100]
    python -m microduck_challenges.evaluation compare <name A> <name B>
"""

import argparse
import sys
from pathlib import Path

from arena.policy import PolicyError

from .evaluate import OUT, SEEDS, compare, default_name, evaluate_and_save
from .metrics import METRICS
from .store import Result


def print_progress(text: str, share: float) -> None:
    """The sweep, then every quarter of the runs."""
    if not text.startswith("Run") or round(100 * share) % 25 == 0:
        print(f"{text}...", flush=True)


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
    run.add_argument("--seeds", type=int, default=SEEDS, help="how many, from 101 up (default: %(default)s)")
    pair = commands.add_parser("compare", help="compare two saved evaluations")
    pair.add_argument("a")
    pair.add_argument("b")
    args = parser.parse_args(argv)

    try:
        if args.action == "run":
            if args.seeds < 1:
                parser.error("--seeds must be at least 1")
            name = args.name or default_name(args.policy)
            result = evaluate_and_save(args.policy, name, args.out, args.vx, args.seeds, print_progress)
            print(run_report(result))
            print(f"saved to {args.out / name}")
        else:
            a, b, diffs, folder = compare(args.a, args.b, args.out)
            report = compare_report(a, b, diffs)
            (folder / "report.txt").write_text(report + "\n", encoding="utf-8")
            print(report)
            print(f"plots saved to {folder}")
    except (PolicyError, ValueError, FileNotFoundError) as exc:
        print(exc, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
