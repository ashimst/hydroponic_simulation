"""Fixed evaluation protocol: every arm is scored on the same held-out scenarios.

Scenarios: 12 transplant dates spread over the held-out weather year x 2
randomised physics draws. Each episode reports the four objectives in physical
units; a point (one policy at one preference) is *feasible* only if no crop is
lost in any scenario.
"""
from __future__ import annotations

import numpy as np

from controllers import DoNothing, Privileged, RuleBased
from hydroponics_env.objectives import NAMES, SCALE, as_maximisation, cycle_result

from .envs import make_env, weather_split
from hydroponics_env.sensors import ACTUATOR_NAMES

RELAYS = [ACTUATOR_NAMES.index(a) for a in ("inlet_fan", "exhaust_fan", "light", "heater", "cooler")]

START_DOYS = [15 + 27 * k for k in range(12)]       # mid-Jan .. early Nov (35-day cycle fits the year)
EVAL_SEEDS = (1000, 1001)
SCENARIOS = [(doy, s) for doy in START_DOYS for s in EVAL_SEEDS]
GRID_SCENARIOS = [(doy, EVAL_SEEDS[0]) for doy in START_DOYS]
SMOKE_SCENARIOS = [(15, 1000)]
VAL_SCENARIOS = [(doy, 2000) for doy in (20, 80, 140, 200, 260, 320)]   # last *training* year


def scenarios(smoke=False, grid=False):
    return SMOKE_SCENARIOS if smoke else (GRID_SCENARIOS if grid else SCENARIOS)


def score(mean: dict, weights) -> float:
    """w . (objectives / SCALE) with costs negated: the scalar the reward optimises."""
    return float(np.dot(weights, as_maximisation(mean) / SCALE))


def run_episode(env, act, reset, doy, seed, year=None):
    _, eval_year = weather_split()
    obs, _ = env.reset(seed=seed, options={"start_doy": doy, "year": eval_year if year is None else year})
    reset()
    extra = {"energy_kWh": 0.0, "water_L": 0.0, "cooler_water_L": 0.0, "nutrient_ml": 0.0, "chem_ml": 0.0,
             "cooler_h": 0.0,
             "shield_blocks": 0, "residual_overrides": 0}
    stress, n = [], 0
    prev, switches = None, np.zeros(len(ACTUATOR_NAMES))
    while True:
        obs, _, te, tr, info = env.step(act(obs, n))
        n += 1
        cur = np.array([info[f"act_{a}"] for a in ACTUATOR_NAMES])
        if prev is not None:
            switches += cur != prev
        prev = cur
        extra["energy_kWh"] += info["energy_kWh"]
        extra["water_L"] += info["water_L"]
        extra["cooler_water_L"] += info["cooler_water_L"]
        extra["cooler_h"] += info["act_cooler"] * 0.25
        extra["nutrient_ml"] += info["nutrient_ml"]
        extra["chem_ml"] += info["acid_ml"] + info["base_ml"]
        extra["shield_blocks"] += info.get("shield_blocks", 0)
        extra["residual_overrides"] += info.get("residual_overrides", 0)
        stress.append(info["stress"])
        if te or tr:
            break
    return {"start_doy": doy, "eval_seed": seed, **cycle_result(info["totals"]), **extra,
            "survived": not te, "days": info["day"], "fresh_weight_g": info["fresh_weight_g_per_plant"],
            "tipburn": info["q_tipburn"], "bolting": info["q_bolting"], "visual": info["q_visual"],
            "mean_stress": float(np.mean(stress)),
            # actuator chatter: on/off transitions per day; relays = fans, heater, lamp, cooler
            "relay_switches_per_day": float(switches[RELAYS].sum() / max(info["day"], 1e-9)),
            **{f"switches_per_day_{a}": float(switches[i] / max(info["day"], 1e-9))
               for i, a in enumerate(ACTUATOR_NAMES)}}


def summarise(episodes, weights) -> dict:
    keys = [k for k, v in episodes[0].items() if isinstance(v, (int, float, bool)) and k not in
            ("start_doy", "eval_seed")]
    mean = {k: float(np.mean([e[k] for e in episodes])) for k in keys}
    return {"weights": list(map(float, weights)), "mean": mean, "feasible": all(e["survived"] for e in episodes),
            "score": score(mean, weights), "objectives": {k: mean[k] for k in NAMES}, "episodes": episodes}


def baseline_actor(controller, env, setpoints=None):
    if controller == "do_nothing":
        c = DoNothing()
    elif controller == "privileged":
        c = Privileged(env, setpoints=setpoints)
    elif controller in ("pid_simc", "pid_tuned"):
        from controllers import PIDController
        from .pid import load_gains
        c = PIDController(load_gains(controller.split("_")[1]))
    else:
        c = RuleBased(setpoints=setpoints)
    return c.act, c.reset


def evaluate_point(arm, weights, smoke=False, actor=None, setpoints=None, grid=False, validation=False,
                   controller=None):
    """Evaluate one policy at one preference on every scenario.

    ``actor`` is a PolicyActor for learners; baselines build their controller
    per episode.
    """
    episodes = []
    year = weather_split()[0][-1] if validation else None
    todo = (SMOKE_SCENARIOS if smoke else VAL_SCENARIOS) if validation else scenarios(smoke, grid)
    for doy, seed in todo:
        env = make_env(arm, seed, smoke, weights=weights, train=False)
        if actor is not None:
            act, reset = actor.act, actor.reset
        elif controller is not None:           # a ready-made controller (e.g. a PID candidate)
            act, reset = controller.act, controller.reset
        else:
            act, reset = baseline_actor(arm.controller, env, setpoints)
        episodes.append(run_episode(env, act, reset, doy, seed, year))
    return summarise(episodes, weights)
