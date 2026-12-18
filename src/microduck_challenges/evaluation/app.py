"""Pick two sprint checkpoints, see how they compare. Start it with dashboard.cmd at the repo's root."""

from pathlib import Path

import pandas as pd
import streamlit as st

from microduck_challenges.evaluation import evaluate as ev
from microduck_challenges.evaluation import recipe as rc
from microduck_challenges.evaluation.metrics import METRICS

PLOTS = {  # tab: (file, width on the page, what to look for, description for screen readers)
    "Down the lane": ("profiles.svg", 720, "The line is the median run, the band holds the middle 80% of runs. "
                      "Dips in speed show where time is lost; the middle panel shows drift toward the walls.",
                      "Speed, sideways position and pitch of both policies against distance"),
    "Sprint times": ("sprint_times.svg", 900, "Further left is faster. Steeper is more consistent. "
                     "A curve that stops short of 100% did not finish the rest of its runs.",
                     "Share of runs finished by each time, for both policies"),
    "Stability": ("stability.svg", 1240, "Each dot is one run. Lower is steadier.",
                  "Eight stability metrics, every run of both policies"),
    "Joint effort": ("joints.svg", 1100, "How hard and how fast each joint works.",
                     "Torque and velocity of every joint for both policies"),
}

st.set_page_config(page_title="Sprint policy comparison", page_icon=":material/sprint:", layout="wide")


@st.cache_data(show_spinner="Comparing and drawing the plots...", max_entries=20)
def compared(a_name: str, b_name: str, stamps: tuple) -> tuple:
    """What the page shows. `stamps` changes when either evaluation is redone, which redraws."""
    a, b, diffs, folder = ev.compare(a_name, b_name, ev.OUT, plot_format="svg")
    images = {file: (folder / file).read_text(encoding="utf-8") for file, *_ in PLOTS.values()}
    return (a.meta, a.summary), (b.meta, b.summary), diffs, images


def evaluate_all(names: list[str], paths: dict) -> None:
    for k, name in enumerate(names):
        bar = st.progress(0.0, text=f"{name}: starting")
        ev.evaluate_and_save(paths[name], name, ev.OUT, report=lambda text, share, n=name, bar=bar:
                             bar.progress(share, text=f"{n} ({k + 1} of {len(names)}): {text}"))


def policy_label(name: str) -> str:
    score = ev.workshop_score(paths[name])
    arena = f" · Arena {score['score']:.2f} s, {score['seeds_finished']}/5" if score else ""
    return f"{name.replace('_model_', ' · checkpoint ')}{arena}"


def policy_card(side: str, meta: dict, summary: dict) -> None:
    time = summary["metrics"]["arena_time_s"]
    with st.container(border=True):
        st.markdown(f"**{side}: {meta['name']}** at {meta['command_vx']:.2f} m/s command")
        with st.container(horizontal=True):
            st.metric("Sprint time", f"{time['mean']:.3f} s", help="Mean over all runs. A run that does not finish "
                      "counts as 50 s, as in the Arena.")
            st.metric("Run-to-run spread (SD)", f"{time['sd']:.3f} s")
            st.metric("Finished", f"{summary['finished']}/{summary['episodes']}")


def verdict(a: str, b: str, diff: dict) -> str:
    low, high = diff["ci95"]
    if low <= 0 <= high:
        return "No clear difference in sprint time between these two policies."
    faster, side = (b, "B") if diff["mean"] < 0 else (a, "A")
    return (f"**{side} ({faster}) is faster by {abs(diff['mean']):.3f} s** on average "
            f"(95% interval {min(abs(low), abs(high)):.3f} to {max(abs(low), abs(high)):.3f} s).")


@st.cache_data(show_spinner=False, max_entries=20)
def recipe_of(run: str, stamp: int) -> tuple[dict, dict] | None:
    """Reward terms and settings of a run. `stamp` changes when its configuration is rewritten."""
    loaded = rc.load(Path(run))
    if loaded is None:
        return None
    env, agent, provenance = loaded
    terms = rc.rewards(env)
    for term in terms.values():
        term["about"] = rc.describe(term["func"])
    return terms, rc.settings(env, agent, provenance)


def recipe_section(names: dict[str, str]) -> None:
    """The training recipe of each policy, side by side, with what changed between them."""
    runs = {side: rc.run_dir(paths[name]) for side, name in names.items()}
    recipes = {}
    for side, run in runs.items():
        if side == "B" and run == runs["A"]:
            st.caption(f"Both checkpoints come from the same run, {run.name}.")
            break
        env_file = run / "params" / "env.yaml"
        recipe = recipe_of(str(run), env_file.stat().st_mtime_ns if env_file.is_file() else 0)
        if recipe is None:
            st.info(f"{side}'s run folder, {run.name}, holds no params/env.yaml: training saves it when it starts.",
                    title=f"No recipe for {side}")
        else:
            recipes[side] = recipe
    if not recipes:
        return
    sides = list(recipes)
    two = len(sides) == 2
    col = (lambda label, side: f"{label} {side}") if two else (lambda label, side: label)

    terms = {}
    for side in sides:
        terms |= {term: cfg for term, cfg in recipes[side][0].items() if term not in terms}
    reward_rows = []
    for term, cfg in terms.items():
        row = {"Term": term, "Function": rc.short(cfg["func"]), "What it does": cfg["about"]}
        mine = {side: recipes[side][0].get(term) for side in sides}
        row |= {col("Weight", s): m["weight"] if m else None for s, m in mine.items()}
        row |= {col("Settings", s): m["settings"] if m else "not in this run" for s, m in mine.items()}
        if two:
            row["Changed"] = "" if mine["A"] == mine["B"] else "Yes"
        reward_rows.append(row)

    sections = {}
    for side in sides:
        for section, values in recipes[side][1].items():
            sections.setdefault(section, {})
            sections[section] |= {key: None for key in values}
    setting_tables = {}
    for section, keys in sections.items():
        rows = []
        for key in keys:
            row = {"Setting": key} | {col("Value", side): recipes[side][1].get(section, {}).get(key, "")
                                       for side in sides}
            if two:
                row["Changed"] = "" if len(set(list(row.values())[1:])) == 1 else "Yes"
            rows.append(row)
        setting_tables[section] = pd.DataFrame(rows)

    def label(name: str, table: pd.DataFrame) -> str:
        changed = (table["Changed"] == "Yes").sum() if two else 0
        return f"{name} ({changed} changed)" if changed else name

    rewards_table = pd.DataFrame(reward_rows)
    if two:
        st.caption("Changed marks what differs between A's run and B's run.")
    tabs = st.tabs([label("Reward", rewards_table),
                    *(label(section, table) for section, table in setting_tables.items())])
    with tabs[0]:
        st.caption("Weights as training used them; a negative weight is a penalty. \"What it does\" describes "
                   "the function as the code installed now has it.")
        st.dataframe(rewards_table, hide_index=True, height="content",
                     column_config={col("Weight", s): st.column_config.NumberColumn(format="%.3g") for s in sides},
                     alt="Every reward term of the run, with its weight and settings")
    for tab, (section, table) in zip(tabs[1:], setting_tables.items()):
        with tab:
            st.dataframe(table, hide_index=True, height="content", alt=f"{section} settings of the run")


def metrics_table(a: dict, b: dict, diffs: dict) -> pd.DataFrame:
    return pd.DataFrame([
        {
            "Metric": f"{METRICS[key][0]} ({METRICS[key][1]})",
            "A": a["metrics"][key]["mean"], "A spread (SD)": a["metrics"][key]["sd"],
            "B": b["metrics"][key]["mean"], "B spread (SD)": b["metrics"][key]["sd"],
            "B - A": d["mean"], "95% interval": f"{d['ci95'][0]:+.3f} to {d['ci95'][1]:+.3f}",
            "Clear difference": "No" if d["ci95"][0] <= 0 <= d["ci95"][1] else "Yes",
        }
        for key, d in diffs.items()
    ])


st.title("Sprint policy comparison", anchor=False)

paths = ev.checkpoints(ev.RUNS)
if len(paths) < 2:
    st.info(f"Found {len(paths)} exported checkpoints under {ev.RUNS}; a comparison needs two. Open the workshop "
            "once after a training: it exports every checkpoint.", title="Nothing to compare yet")
    st.stop()

done = {name for name, path in paths.items() if ev.is_evaluated(name, path, ev.OUT)}
names = list(paths)
ready = [n for n in names if n in done]
start = (ready + [n for n in names if n not in done])[:2]
left, right = st.columns(2)
a_name = left.selectbox("Policy A (blue)", names, index=names.index(start[0]), format_func=policy_label, key="a")
b_name = right.selectbox("Policy B (orange)", names, index=names.index(start[1]), format_func=policy_label, key="b")
if a_name == b_name:
    st.info("Pick two different policies.")
    st.stop()

with st.expander("Reward and training settings", icon=":material/tune:"):
    recipe_section({"A": a_name, "B": b_name})

missing = [n for n in (a_name, b_name) if n not in done]
if missing:
    st.markdown(f"Not evaluated yet: **{'** and **'.join(missing)}**. Each takes about a minute, once. "
                "Changing a policy above while it runs cancels it.")
    if st.button("Evaluate and compare", type="primary", icon=":material/play_arrow:", key="evaluate"):
        evaluate_all(missing, paths)
        st.rerun()
    st.stop()

stamps = tuple((ev.OUT / n / "summary.json").stat().st_mtime_ns for n in (a_name, b_name))
try:
    (a_meta, a_summary), (b_meta, b_summary), diffs, images = compared(a_name, b_name, stamps)
except ValueError as exc:  # different seeds or library versions
    st.warning(str(exc), title="These evaluations do not match")
    if st.button("Evaluate both again", type="primary", icon=":material/replay:", key="again"):
        evaluate_all([a_name, b_name], paths)
        st.rerun()
    st.stop()

left, right = st.columns(2)
with left:
    policy_card("A", a_meta, a_summary)
with right:
    policy_card("B", b_meta, b_summary)
st.markdown(verdict(a_name, b_name, diffs["arena_time_s"]))

*plot_tabs, numbers = st.tabs([*PLOTS, "All numbers"])
for tab, (file, width, reading, alt) in zip(plot_tabs, PLOTS.values()):
    with tab:
        st.caption(reading)
        st.image(images[file], alt=alt, width=width)
with numbers:
    st.caption("Both policies ran the same seeds. \"Clear difference\" means the 95% interval leaves out zero. "
               "It is about these two checkpoints, not about their training recipes.")
    st.dataframe(
        metrics_table(a_summary, b_summary, diffs), hide_index=True, height="content",
        column_config={c: st.column_config.NumberColumn(format="%.3f")
                       for c in ("A", "A spread (SD)", "B", "B spread (SD)", "B - A")},
        alt="Every metric for both policies, with the difference and its interval",
    )
