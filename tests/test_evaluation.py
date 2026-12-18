"""The sprint evaluation: recording changes nothing, and the numbers mean what they say."""

import dataclasses
import json
import shutil
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from arena import runner
from arena.constants import CTRL_DT, NUM_JOINTS
from arena.course import compile_course
from arena.manifest import load_event
from arena.policy import load_policy

import microduck_challenges
from microduck_challenges.evaluation import __main__ as cli
from microduck_challenges.evaluation import evaluate as ev
from microduck_challenges.evaluation.metrics import METRICS, episode_metrics, paired_difference, pitch, wilson
from microduck_challenges.evaluation.record import run_recorded
from microduck_challenges.evaluation.store import load

pytestmark = pytest.mark.challenge("sprint_2m")

WALKER = Path(microduck_challenges.__file__).parent / "sock_heist_6m" / "walker.onnx"
VX = 0.4


class Flailing:
    """Falls over, always."""

    sha256 = "flailing"

    def act(self, obs):
        return np.full(NUM_JOINTS, 1.5, dtype=np.float32)


@pytest.fixture(scope="module")
def sprint():
    manifest = load_event("sprint-2m")
    return SimpleNamespace(manifest=manifest, model=compile_course(manifest), command=manifest.command_at(VX))


@pytest.fixture(scope="module")
def recorded(sprint):
    return run_recorded(sprint.manifest, load_policy(WALKER), 101, sprint.model, sprint.command)


def test_recording_does_not_change_the_run(sprint, recorded):
    plain = runner.run_once(sprint.manifest, load_policy(WALKER), 101, model=sprint.model, command=sprint.command)
    outcome, _ = recorded
    assert (outcome.status, outcome.time_s, outcome.progress_m) == (plain.status, plain.time_s, plain.progress_m)
    np.testing.assert_array_equal(outcome.trace, plain.trace)
    assert runner._Sim.__name__ == "_Sim"  # put back


def test_telemetry_lines_up_with_the_arena_trace(recorded):
    outcome, telemetry = recorded
    timed = telemetry["t"] > 0
    assert timed.sum() == len(outcome.trace)
    np.testing.assert_array_equal(telemetry["trunk_pos"][timed], outcome.trace[:, :3])
    np.testing.assert_array_equal(telemetry["joint_pos"][timed], outcome.trace[:, 7:])
    # Position is the integral of the recorded velocity, so frame and units are right.
    moved = telemetry["trunk_lin_vel"][timed, 0].sum() * CTRL_DT
    assert moved == pytest.approx(outcome.progress_m, abs=0.05)
    # The feet carry the robot's weight on average.
    assert telemetry["foot_force"][timed].sum(axis=1).mean() > 1.0


def test_metrics_agree_with_the_referee(sprint, recorded):
    outcome, telemetry = recorded
    row = episode_metrics(outcome, telemetry, 2.0, 50.0)
    assert outcome.status == "finish"
    assert row["arena_time_s"] == row["time_s"] == outcome.time_s
    assert row["mean_speed"] == pytest.approx(2.0 / outcome.time_s)
    assert row["max_tilt_deg"] < 60


def test_a_fall_counts_as_the_time_limit(sprint):
    outcome, telemetry = run_recorded(sprint.manifest, Flailing(), 101, sprint.model, sprint.command)
    row = episode_metrics(outcome, telemetry, 2.0, 50.0)
    assert row["status"] == "fall" and row["arena_time_s"] == 50.0
    assert np.isnan(row["time_s"]) and np.isnan(row["second_half_speed"])
    assert row["max_tilt_deg"] > 60


def test_pitch_is_positive_leaning_forward():
    lean = np.radians(10)
    assert pitch(np.array([[np.sin(lean), 0.0, -np.cos(lean)]]))[0] == pytest.approx(lean)


def test_paired_difference_skips_seeds_without_both():
    d = paired_difference(np.array([1.0, 2.0, np.nan, 4.0]), np.array([2.0, 3.0, 9.0, 5.0]))
    assert d["n"] == 3 and d["mean"] == pytest.approx(1.0)
    assert paired_difference(np.array([np.nan, 1.0]), np.array([1.0, 1.0])) is None


def test_wilson_is_not_certain_at_100_percent():
    low, high = wilson(100, 100)
    assert 0.96 < low < 0.97 and high == pytest.approx(1.0)


def test_default_name_drops_the_date_and_the_workshop_folder():
    path = Path("logs/rsl_rl/sprint_2m/2026-12-11_20-29-57_speed3-warm/workshop/model_1900.onnx")
    assert ev.default_name(path) == "speed3-warm_model_1900"


def test_run_then_compare(tmp_path, monkeypatch, capsys):
    """End to end, against a policy that never finishes: the case with the most missing numbers."""
    out = ["--out", str(tmp_path)]
    base = ["run", str(WALKER), "--vx", str(VX), "--seeds", "3"]
    assert cli.main([*out, *base, "--name", "walker"]) == 0
    with monkeypatch.context() as m:
        m.setattr(ev, "load_policy", lambda path: Flailing())
        assert cli.main([*out, *base, "--name", "flailing"]) == 0

    saved = load(tmp_path / "walker")
    assert [e["seed"] for e in saved.episodes] == [101, 102, 103]
    assert set(METRICS) <= set(saved.episodes[0])
    assert sum(len(run["t"]) for _, run in saved.runs()) == len(saved.telemetry["t"])

    assert cli.main([*out, "compare", "walker", "flailing"]) == 0
    assert "success 0%" in capsys.readouterr().out
    written = {p.name for p in (tmp_path / "compare" / "walker_vs_flailing").iterdir()}
    assert written == {"report.txt", "comparison.json", "sprint_times.png", "profiles.png", "stability.png", "joints.png"}

    # Different seeds are not the same conditions.
    other = dataclasses.replace(saved, meta={**saved.meta, "seeds": [1, 2, 3]})
    with pytest.raises(ValueError, match="seeds"):
        ev.check_comparable(saved, other)


def _checkpoint(runs: Path, run: str, n: int, score: dict | None = None) -> Path:
    """The walker, filed as the workshop files a checkpoint."""
    path = runs / run / "workshop" / f"model_{n}.onnx"
    path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy(WALKER, path)
    if score:
        path.with_suffix(".json").write_text(json.dumps(score))
    return path


SCORED = {"runner_version": ev.RUNNER_VERSION, "score": 10.4, "seeds_finished": 5, "command_vx": VX}


def test_checkpoints_are_newest_first_and_never_share_a_name(tmp_path):
    for run, n in (("2026-01-01_00-00-00_fast", 50), ("2026-01-02_00-00-00_slow", 900),
                   ("2026-01-02_00-00-00_slow", 1000), ("2026-01-03_00-00-00_fast", 50)):
        _checkpoint(tmp_path, run, n)
    assert list(ev.checkpoints(tmp_path)) == [
        "2026-01-03_00-00-00_fast_model_50", "slow_model_1000", "slow_model_900", "2026-01-01_00-00-00_fast_model_50"]


def test_a_workshop_score_of_another_arena_version_is_not_reused(tmp_path):
    assert ev.workshop_score(_checkpoint(tmp_path, "r", 1, SCORED))["command_vx"] == VX
    assert ev.workshop_score(_checkpoint(tmp_path, "r", 2, {**SCORED, "runner_version": -1})) is None
    assert ev.workshop_score(_checkpoint(tmp_path, "r", 3)) is None


def test_dashboard_evaluates_what_is_missing_then_compares(tmp_path, monkeypatch):
    testing = pytest.importorskip("streamlit.testing.v1")
    monkeypatch.setattr(ev, "RUNS", tmp_path / "runs")
    monkeypatch.setattr(ev, "OUT", tmp_path / "out")
    monkeypatch.setattr(ev.evaluate_and_save, "__defaults__", (None, 2, lambda text, share: None))  # 2 seeds
    app = testing.AppTest.from_file(str(Path(ev.__file__).with_name("app.py")), default_timeout=120)
    assert "needs two" in app.run().info[0].value

    old = _checkpoint(tmp_path / "runs", "2026-01-01_00-00-00_old", 1, SCORED)
    _checkpoint(tmp_path / "runs", "2026-01-02_00-00-00_new", 2, SCORED)
    app.run()
    assert not app.exception
    assert (app.selectbox(key="a").value, app.selectbox(key="b").value) == ("new_model_2", "old_model_1")
    app.button(key="evaluate").click().run()
    assert not app.exception
    assert [m.value for m in app.metric if m.label == "Finished"] == ["2/2", "2/2"]
    assert any("No clear difference" in m.value for m in app.markdown)  # the same policy twice
    assert len(app.dataframe[0].value) == len(METRICS)

    old.write_bytes(old.read_bytes() + b"\0")  # retrained under the same name: the old result is not its own
    assert not ev.is_evaluated("old_model_1", old, tmp_path / "out")
