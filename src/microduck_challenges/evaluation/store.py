"""An evaluation on disk: summary.json, episodes.csv and telemetry.npz in one folder."""

import csv
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

_TEXT = ("status",)


@dataclass
class Result:
    meta: dict  # what was run: policy, command, seeds, versions
    summary: dict
    episodes: list[dict]
    telemetry: dict[str, np.ndarray]  # every episode's rows end to end; `seed` says whose a row is

    @property
    def name(self) -> str:
        return self.meta["name"]

    def column(self, key: str) -> np.ndarray:
        return np.array([e[key] for e in self.episodes], dtype=float)

    def runs(self):
        """(episode, its telemetry), in seed order."""
        seeds = self.telemetry["seed"]
        for episode in self.episodes:
            rows = seeds == episode["seed"]
            yield episode, {k: v[rows] for k, v in self.telemetry.items()}


def save(result: Result, folder: Path) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(folder / "telemetry.npz", **result.telemetry)
    with open(folder / "episodes.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(result.episodes[0]))
        writer.writeheader()
        writer.writerows(result.episodes)
    report = {"meta": result.meta, "summary": result.summary}
    (folder / "summary.json").write_text(json.dumps(report, indent=1), encoding="utf-8")


def load(folder: Path) -> Result:
    report = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
    with open(folder / "episodes.csv", newline="", encoding="utf-8") as f:
        episodes = [{k: v if k in _TEXT else float(v) for k, v in row.items()} for row in csv.DictReader(f)]
    with np.load(folder / "telemetry.npz") as archive:
        telemetry = {k: archive[k] for k in archive.files}
    return Result(report["meta"], report["summary"], episodes, telemetry)
