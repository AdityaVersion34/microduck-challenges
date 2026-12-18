"""Copy the last working Kaggle notebook to a new one, changing only the per-run names.

Only the values listed in FIELDS are touched; every other byte of the notebook is kept.
The script refuses to write if it cannot prove that (see `_check`).

    python scripts/new_kaggle_run.py microduck-sprint-v1.ipynb                # show current values
    python scripts/new_kaggle_run.py microduck-sprint-v1.ipynb microduck-sprint-v2.ipynb \
        --checkpoint speed3_1750.pt --start-run from-speed3-1750 --run-name speed4

Usage and the per-run checklist: README.md, "Train on Kaggle".
"""

from __future__ import annotations

import argparse
import difflib
import json
import re
import sys
from pathlib import Path

NAME = r"[A-Za-z0-9_.-]+"

# field -> (value format, [(pattern with one group = the value, occurrences expected)])
FIELDS: dict[str, tuple[str, list[tuple[str, int]]]] = {
    # Checkpoint file name inside the attached Kaggle dataset (cells: find, warm start).
    "checkpoint": (rf"{NAME}\.pt", [
        (r"-name '([^']+)'", 2),
        (r"Expected exactly one (\S+?); found", 1),
    ]),
    # Run folder the warm-start checkpoint is written to and training resumes from.
    "start_run": (NAME, [
        (r"logs/rsl_rl/sprint_2m/([^/\s]+)/model_0\.pt", 1),
        (r'"--agent\.load-run", "([^"]+)"', 1),
    ]),
    # Name of the new training run (suffix of the output log folder).
    "run_name": (NAME, [(r'"--agent\.run-name", "([^"]+)"', 1)]),
    "iterations": (r"[1-9][0-9]*", [(r'"--agent\.max-iterations", "([^"]+)"', 1)]),
    "seed": (r"[0-9]+", [(r'"--agent\.seed", "([^"]+)"', 1)]),
}


def _dump(nb: dict, end: str) -> str:
    # Kaggle/Jupyter format: indent=1, non-ASCII kept; `end` keeps the source's trailing newline (or none).
    return json.dumps(nb, indent=1, ensure_ascii=False) + end


def _lines(nb: dict):
    for cell in nb["cells"]:
        src = cell["source"]
        if isinstance(src, str):
            cell["source"] = src = src.splitlines(keepends=True)
        for i in range(len(src)):
            yield src, i


def extract(nb: dict) -> dict[str, str]:
    values = {}
    for field, (_, patterns) in FIELDS.items():
        found = []
        for pattern, expected in patterns:
            hits = [m.group(1) for src, i in _lines(nb) for m in re.finditer(pattern, src[i])]
            if len(hits) != expected:
                raise SystemExit(f"{field}: pattern {pattern!r} matched {len(hits)} times, expected {expected}. "
                                 "The notebook layout changed; update FIELDS in this script.")
            found += hits
        if len(set(found)) != 1:
            raise SystemExit(f"{field}: inconsistent values in notebook: {sorted(set(found))}")
        values[field] = found[0]
    return values


def substitute(nb: dict, new: dict[str, str]) -> None:
    for field, value in new.items():
        for pattern, _ in FIELDS[field][1]:
            for src, i in _lines(nb):
                src[i] = re.sub(pattern, lambda m: m.group(0)[: m.start(1) - m.start(0)] + value
                                + m.group(0)[m.end(1) - m.start(0):], src[i])


def _check(original_text: str, old: dict[str, str], new: dict[str, str], new_text: str) -> None:
    nb = json.loads(new_text)
    got = extract(nb)
    if got != {**old, **new}:
        raise SystemExit(f"Post-check failed: notebook values {got} != requested {new}")
    substitute(nb, {f: old[f] for f in new})  # undo the change: must give back the exact original bytes
    if _dump(nb, _end(original_text)) != original_text:
        raise SystemExit("Post-check failed: reverting the new values does not reproduce the original notebook.")


def _end(text: str) -> str:
    return "\n" if text.endswith("\n") else ""


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("source", type=Path, help="last working notebook")
    p.add_argument("output", type=Path, nargs="?", help="new notebook to write (omit to just show values)")
    for field in FIELDS:
        p.add_argument("--" + field.replace("_", "-"), dest=field)
    p.add_argument("--force", action="store_true", help="overwrite output if it exists")
    a = p.parse_args()

    text = a.source.read_bytes().decode("utf-8")
    nb = json.loads(text)
    if _dump(nb, _end(text)) != text:
        raise SystemExit(f"{a.source} is not in standard notebook JSON format; refusing to rewrite it.")
    old = extract(nb)

    print(f"{a.source}:")
    for field, value in old.items():
        print(f"  --{field.replace('_', '-'):<12} {value}")

    new = {f: getattr(a, f) for f in FIELDS if getattr(a, f) is not None and getattr(a, f) != old[f]}
    if a.output is None:
        if new:
            raise SystemExit("Give an output notebook path to apply changes.")
        return
    if not new:
        raise SystemExit("Nothing to change: pass at least one --field with a new value.")
    for field, value in new.items():
        if not re.fullmatch(FIELDS[field][0], value):
            raise SystemExit(f"--{field.replace('_', '-')} {value!r}: must match {FIELDS[field][0]}")
    if a.output.resolve() == a.source.resolve():
        raise SystemExit("Output must be a new file; the source notebook is kept as the last working copy.")
    if a.output.exists() and not a.force:
        raise SystemExit(f"{a.output} exists; pass --force to overwrite.")

    substitute(nb, new)
    new_text = _dump(nb, _end(text))
    _check(text, old, new, new_text)
    a.output.write_bytes(new_text.encode("utf-8"))

    sys.stdout.writelines(difflib.unified_diff(
        text.splitlines(keepends=True), new_text.splitlines(keepends=True),
        str(a.source), str(a.output), n=0))
    print(f"\nWrote {a.output}. Attach the Kaggle dataset containing "
          f"{new.get('checkpoint', old['checkpoint'])} before running.")


if __name__ == "__main__":
    main()
