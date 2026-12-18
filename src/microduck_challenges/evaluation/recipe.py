"""What a checkpoint was trained with: its reward terms and settings.

Training writes the full environment and PPO configuration of a run to `params/env.yaml` and
`params/agent.yaml` when it starts. Reading them, not `env.py`, gives each checkpoint its own recipe,
and a reward term added later shows up without any change here.
"""

import importlib
import inspect
import json
from functools import cache
from pathlib import Path

import yaml


class _Loader(yaml.SafeLoader):
    """Reads the python tags of these files as plain data, importing nothing."""


_Loader.add_multi_constructor("tag:yaml.org,2002:python/name:", lambda loader, suffix, node: suffix)
_Loader.add_constructor("tag:yaml.org,2002:python/tuple", lambda loader, node: loader.construct_sequence(node))
_Loader.add_multi_constructor("tag:yaml.org,2002:python/object/apply:", lambda loader, suffix, node: None)


def run_dir(checkpoint: Path) -> Path:
    """.../<run>/workshop/model_1900.onnx -> .../<run>"""
    folder = checkpoint.resolve().parent
    return folder.parent if folder.name == "workshop" else folder


def load(run: Path) -> tuple[dict, dict, dict] | None:
    """(env, agent, provenance) of a run, or None if training saved no configuration in it."""
    params = run / "params"
    if not (params / "env.yaml").is_file():
        return None
    env, agent = (yaml.load((params / f"{n}.yaml").read_text(encoding="utf-8"), Loader=_Loader)
                  for n in ("env", "agent"))
    provenance = run / "provenance.json"
    return env, agent, json.loads(provenance.read_text(encoding="utf-8")) if provenance.is_file() else {}


def fmt(value) -> str:
    """A setting in one line: 4 significant digits, selectors reduced to what they select, unset fields left out."""
    if isinstance(value, float):
        return f"{value:.4g}"
    if isinstance(value, list):
        return "(" + ", ".join(fmt(v) for v in value) + ")"
    if isinstance(value, dict):
        if "preserve_order" in value:  # which joints, bodies or sites of an entity a term reads
            return value["name"] + "".join(f"[{', '.join(v)}]" for k, v in value.items() if k.endswith("_names") and v)
        return ", ".join(f"{k}={fmt(v)}" for k, v in value.items() if v is not None)
    return str(value)


def short(func: str) -> str:
    """mjlab.tasks.velocity.mdp.rewards.feet_air_time -> feet_air_time"""
    return func.rsplit(".", 1)[-1]


# Plain descriptions of reward functions whose docstring, in a package not edited here, is wrong or
# too vague to read a recipe by. Keyed by the function's full path, so a term keeps its description
# under any name and weight. A function written in this repository needs no entry: fix its docstring.
ABOUT = {
    "mjlab.tasks.velocity.mdp.rewards.track_angular_velocity":
        "Reward, 0 to 1: exp(-(turn-rate error² + roll rate² + pitch rate²) / std²). Pays for turning at "
        "the commanded rate (0 in the sprint) with a trunk that does not rock or pitch; it never uses a "
        "heading error.",
    "mjlab.tasks.velocity.mdp.rewards.upright":
        "Reward, 0 to 1: exp(-tilt² / std²), tilt being how far gravity leans in the trunk's frame. "
        "Highest with the trunk level.",
    "mjlab.tasks.velocity.mdp.rewards.variable_posture":
        "Reward, 0 to 1 (not a penalty): exp(-mean(joint error² / std²)) over the selected joints, highest "
        "at the default pose. Each joint's std is std_standing below walking_threshold of commanded speed, "
        "std_walking up to running_threshold, std_running above.",
    "mjlab.tasks.velocity.mdp.rewards.body_angular_velocity_penalty":
        "Penalty: roll rate² + pitch rate² of the body; yaw rate is free. Discourages rocking.",
    "mjlab.tasks.velocity.mdp.rewards.angular_momentum_penalty":
        "Penalty: squared magnitude of the whole robot's angular momentum. Discourages spinning and "
        "flailing.",
    "mjlab.tasks.velocity.mdp.rewards.feet_air_time":
        "Reward, 0 to 2 per step: +1 for each foot that has been in the air between threshold_min and "
        "threshold_max seconds, every step it stays there; nothing at landing. Only while the commanded "
        "speed is above command_threshold. Favors steps of that length over shuffling or long hops.",
    "mjlab.tasks.velocity.mdp.rewards.feet_clearance":
        "Penalty: per foot, |height above ground - target_height| x horizontal foot speed. A moving foot "
        "should be at target_height: lower or higher both cost. Only while the commanded speed is above "
        "command_threshold.",
    "mjlab.tasks.velocity.mdp.rewards.feet_swing_height":
        "Penalty at each landing: (peak swing height / target_height - 1)² per foot. A step peaking at "
        "target_height is free; one twice as high costs as much as one that never lifts. Only while the "
        "commanded speed is above command_threshold.",
    "mjlab.tasks.velocity.mdp.rewards.feet_slip":
        "Penalty: squared horizontal speed of each foot touching the ground. Only while the commanded "
        "speed is above command_threshold.",
    "mjlab.tasks.velocity.mdp.rewards.self_collision_cost":
        "Penalty: the number of self-contacts this step (with a force history, of substeps with a contact "
        "above force_threshold), so it can exceed 1.",
}


@cache
def describe(func: str) -> str:
    """The function's entry in ABOUT, else the first paragraph of its docstring in the code installed now.

    Empty when that code no longer has the function, for example a reward term since deleted."""
    if func in ABOUT:
        return ABOUT[func]
    module, name = func.rsplit(".", 1)
    try:
        doc = inspect.getdoc(getattr(importlib.import_module(module), name)) or ""
    except (ImportError, AttributeError):
        return ""
    return " ".join(doc.split("\n\n", 1)[0].split())


def rewards(env: dict) -> dict[str, dict]:
    """Every reward term, in the order the environment adds them."""
    return {term: {"weight": cfg["weight"], "func": cfg["func"], "settings": fmt(cfg["params"])}
            for term, cfg in env["rewards"].items()}


def settings(env: dict, agent: dict, provenance: dict) -> dict[str, dict[str, str]]:
    """Everything else that shapes the training, by section, each value already in one line."""
    algorithm = {k: v for k, v in agent["algorithm"].items() if k != "class_name"}

    def network(cfg: dict) -> dict[str, str]:
        out = {"layers": fmt(cfg["hidden_dims"]), "activation": cfg["activation"],
               "observation normalization": fmt(cfg["obs_normalization"])}
        if cfg.get("rnn_type"):
            out["recurrent"] = f"{cfg['rnn_type']} {cfg['rnn_num_layers']}x{cfg['rnn_hidden_dim']}"
        if cfg.get("distribution_cfg"):
            out["initial action noise (std)"] = fmt(cfg["distribution_cfg"]["init_std"])
        return out

    commands = {}
    for name, cfg in env["commands"].items():
        for key, value in cfg.items():
            if key in ("debug_vis", "viz", "entity_name"):
                continue
            if key == "ranges" and isinstance(value, dict):
                commands |= {f"{name}.{axis}": fmt(r) for axis, r in value.items()}
            else:
                commands[f"{name}.{key}"] = fmt(value)

    sections = {
        "Run": {k: fmt(provenance[k]) for k in ("commit", "dirty", "started", "note") if k in provenance},
        "Training": {
            "parallel environments": fmt(env["scene"]["num_envs"]),
            "iterations": fmt(agent["max_iterations"]),
            "seed": fmt(agent["seed"]),
            "steps per environment per iteration": fmt(agent["num_steps_per_env"]),
            "checkpoint every (iterations)": fmt(agent["save_interval"]),
            "episode length (s)": fmt(env["episode_length_s"]),
            "control period (s)": fmt(env["decimation"] * env["sim"]["mujoco"]["timestep"]),
            "resumed from": f"{agent['load_run']}/{agent['load_checkpoint']}" if agent["resume"] else "no",
        },
        "PPO": {k: fmt(v) for k, v in algorithm.items() if v is not None},
        "Actor network": network(agent["actor"]),
        "Critic network": network(agent["critic"]),
        "Commands": commands,
        "Terminations": {name: f"{short(cfg['func'])}({fmt(cfg['params'])})"
                         for name, cfg in env["terminations"].items()},
        "Curriculum": {name: f"{short(cfg['func'])}({fmt(cfg['params'])})"
                       for name, cfg in env["curriculum"].items()},
        "Domain randomization": {
            name: f"{cfg['mode']}{' every ' + fmt(cfg['interval_range_s']) + ' s' if cfg.get('interval_range_s') else ''}: "
                  f"{short(cfg['func'])}({fmt(cfg['params'])})"
            for name, cfg in env["events"].items()},
    }
    return {section: values for section, values in sections.items() if values}
