"""Run a policy through the Arena's own `run_once`, keeping the state the Arena throws away.

`run_once` returns the trunk's pose and the joint angles only. Its simulation object, `_Sim`, has a
`record` method it calls once per control step, so for the length of a run we swap in a subclass
that also copies velocities, torques, contacts and actions. The physics, the control loop and the
referee stay the Arena's: tests/test_evaluation.py checks a recorded run is bit-identical to a
plain one.
"""

from contextlib import contextmanager

import mujoco
import numpy as np
from arena import runner
from arena.constants import CTRL_DT

FEET = ("left_foot_collision", "right_foot_collision")
WALLS = ("wall_left", "wall_right")
_WORLD_DOWN = np.array([0.0, 0.0, -1.0])


def _contacts(model, data) -> tuple[np.ndarray, bool]:
    """Normal force (N) under the left and right foot, and whether anything touches a wall."""
    feet = [model.geom(name).id for name in FEET]
    walls = {model.geom(name).id for name in WALLS}
    floor = model.geom("floor").id
    force, normal, wall = np.zeros(6), np.zeros(2), False
    for i in range(data.ncon):
        contact = data.contact[i]
        pair = {int(contact.geom1), int(contact.geom2)}
        mujoco.mj_contactForce(model, data, i, force)
        if pair & walls and force[0] > 0:
            wall = True
        if floor in pair:
            for k, foot in enumerate(feet):
                if foot in pair:
                    normal[k] += force[0]
    return normal, wall


def _snapshot(sim) -> dict:
    """One control step: the state after it, and the action that was applied during it."""
    model, data, duck = sim.model, sim.data, sim.ducks[0]
    adr = duck.adr
    free_dof = model.jnt_dofadr[model.body_jntadr[adr.trunk]]
    foot_force, wall = _contacts(model, data)
    return {
        "trunk_pos": data.qpos[adr.free : adr.free + 3].copy(),
        "trunk_quat": data.qpos[adr.free + 3 : adr.free + 7].copy(),
        "trunk_lin_vel": data.qvel[free_dof : free_dof + 3].copy(),  # world frame
        "trunk_ang_vel": data.qvel[free_dof + 3 : free_dof + 6].copy(),  # trunk frame
        "projected_gravity": data.xmat[adr.trunk].reshape(3, 3).T @ _WORLD_DOWN,
        "joint_pos": data.qpos[adr.qpos].copy(),
        "joint_vel": data.qvel[adr.dof].copy(),
        "joint_torque": data.qfrc_actuator[adr.dof].copy(),
        "action": duck.last_action.copy(),
        "foot_force": foot_force,
        "wall_contact": wall,
    }


@contextmanager
def _recording():
    """Inside this block, every `run_once` appends its snapshots to the yielded list."""
    rows = []
    original = runner._Sim

    class RecordingSim(original):
        def record(self, frames):
            super().record(frames)
            rows.append(_snapshot(self))

    runner._Sim = RecordingSim
    try:
        yield rows
    finally:
        runner._Sim = original


def run_recorded(manifest, policy, seed: int, model, command) -> tuple[runner.RunOutcome, dict]:
    """The Arena's outcome, and its telemetry: one array per field, one row per 20 ms control step.

    `t` is 0 when the clock starts. Rows with t <= 0 are the untimed settle.
    """
    with _recording() as rows:
        outcome = runner.run_once(manifest, policy, seed, model=model, command=command)
    if len(rows) != len(outcome.settle) + len(outcome.trace):
        raise RuntimeError("the Arena no longer records once per control step: update evaluation/record.py")
    telemetry = {
        key: np.array([row[key] for row in rows], dtype=bool if key == "wall_contact" else np.float32)
        for key in rows[0]
    }
    telemetry["t"] = (np.arange(len(rows)) - (len(outcome.settle) - 1)) * CTRL_DT
    return outcome, telemetry
