"""Fixed evaluation protocol: every controller is scored on the same scenarios.

Scenario sets (a scenario = one transplant date + one seed; the seed fixes the
physics draw and the sensor noise, so methods are paired by scenario):

  tune   12 starts on the training years 2019-2021 (classical-controller tuning)
  train  36 starts, monthly over 2019-2021 (SCALE calibration, nominal physics)
  val    fortnightly starts in 2022 (checkpoint and restart selection)
  test   weekly starts in 2023 (primary results; touched once, at the end)
  hot    weekly starts in 2024 (secondary: out-of-distribution hot year)

Every window lies inside its year (``HydroponicsEnv.valid_starts``). Each
episode reports the four objectives in physical units and its own w-score; a
controller is *feasible* only if no crop is lost in any scenario.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np

from controllers import DoNothing, PIDController, Privileged, RuleBased
from hydroponics_env.env import SPLITS
from hydroponics_env.objectives import NAMES, SCALE, as_maximisation, cycle_result
from hydroponics_env.sensors import ACTUATOR_NAMES

from .envs import make_env, rig_facts

RELAYS = [ACTUATOR_NAMES.index(a) for a in ("inlet_fan", "exhaust_fan", "light", "heater", "cooler")]
SPLIT_SEED_BASE = {"tune": 30_000, "train": 40_000, "val": 20_000, "test": 10_000, "hot": 50_000}
SMOKE_SCENARIOS = [(2022, 15, 20_000)]


@lru_cache(maxsize=None)
def _starts(year: int):
    """Day-of-year of every valid 06:00 transplant in ``year`` (whole cycle inside the year)."""
    from hydroponics_env import HydroponicsEnv
    env = HydroponicsEnv(split=None, years=(year,))
    rec = env.weather_record
    return sorted(int(d) for d in rec.doy[env.valid_starts((year,))])


def _every(year, step_days, first=1):
    valid = set(_starts(year))
    return [d for d in range(first, 367, step_days) if d in valid]


@lru_cache(maxsize=None)
def scenarios(split: str) -> tuple:
    """((year, start_doy, seed), ...) for a scenario set."""
    if split == "smoke":
        return tuple(SMOKE_SCENARIOS)
    base = SPLIT_SEED_BASE[split]
    if split == "tune":
        years = SPLITS["train"]
        pts = [(years[k % 3], 20 + 30 * k) for k in range(12)]            # each month once, years rotated
    elif split == "train":
        pts = [(y, 15 + 30 * m) for y in SPLITS["train"] for m in range(11) if 15 + 30 * m in set(_starts(y))]
    elif split == "val":
        pts = [(y, d) for y in SPLITS["val"] for d in _every(y, 14)]
    elif split in ("test", "hot"):
        pts = [(y, d) for y in SPLITS[split] for d in _every(y, 7)]
    else:
        raise ValueError(split)
    return tuple((y, d, base + k) for k, (y, d) in enumerate(pts))


def episode_score(result: dict, weights) -> float:
    return float(np.dot(weights, as_maximisation(result) / SCALE))


def score(mean: dict, weights) -> float:
    """w . (objectives / SCALE) with costs negated: the scalar the reward optimises."""
    return float(np.dot(weights, as_maximisation(mean) / SCALE))


def run_episode(env, act, reset, year, doy, seed, weights) -> dict:
    obs, _ = env.reset(seed=seed, options={"start_doy": doy, "year": year})
    reset()
    acc = {k: 0.0 for k in ("energy_house_kWh", "water_L", "cooler_water_L", "nutrient_ml", "acid_ml", "base_ml",
                            "transpiration_L", "shield_blocks", "shield_penalty", "residual_overrides")}
    acc.update({f"energy_{k}_kWh": 0.0 for k in ("fans", "heater", "cooler", "light", "pumps")})
    blocks = np.zeros(len(ACTUATOR_NAMES))
    on_steps = np.zeros(len(ACTUATOR_NAMES))
    switches = np.zeros(len(ACTUATOR_NAMES))
    prev, stress, ph, n = None, [], [], 0
    while True:
        obs, _, te, tr, info = env.step(act(obs, n))
        n += 1
        cur = np.array([info[f"act_{a}"] for a in ACTUATOR_NAMES])
        if prev is not None:
            switches += cur != prev
        prev = cur
        on_steps += cur
        for k in acc:
            acc[k] += info.get(k, 0.0)
        blocks += [info.get(f"blocks_{a}", 0) for a in ACTUATOR_NAMES]
        stress.append(info["stress"])
        ph.append(info["pH"])
        if te or tr:
            break
    days = max(info["day"], 1e-9)
    res = {"year": year, "start_doy": doy, "seed": seed, **cycle_result(info["totals"]), **acc,
           "survived": not te, "days": info["day"], "fresh_weight_g": info["fresh_weight_g_per_plant"],
           "tipburn": info["q_tipburn"], "bolting": info["q_bolting"], "visual": info["q_visual"],
           "necrosis": info["q_necrosis"], "mean_stress": float(np.mean(stress)),
           "ph_mean": float(np.mean(ph)), "ph_sd": float(np.std(ph)),
           "shield_blocks_per_day": float(blocks.sum() / days),
           "relay_switches_per_day": float(switches[RELAYS].sum() / days),
           **{f"switches_per_day_{a}": float(switches[i] / days) for i, a in enumerate(ACTUATOR_NAMES)},
           **{f"blocks_per_day_{a}": float(blocks[i] / days) for i, a in enumerate(ACTUATOR_NAMES)},
           **{f"duty_{a}": float(on_steps[i] / n) for i, a in enumerate(ACTUATOR_NAMES)}}
    res["score"] = episode_score(res, weights)
    return res


def summarise(episodes, weights) -> dict:
    keys = [k for k, v in episodes[0].items() if isinstance(v, (int, float, bool, np.floating))
            and k not in ("year", "start_doy", "seed")]
    mean = {k: float(np.mean([e[k] for e in episodes])) for k in keys}
    return {"weights": list(map(float, weights)), "mean": mean,
            "feasible": all(e["survived"] for e in episodes),
            "crop_loss_rate": float(np.mean([not e["survived"] for e in episodes])),
            "score": score(mean, weights), "objectives": {k: mean[k] for k in NAMES}, "episodes": episodes}


def classical(controller: str, env, setpoints=None, gains=None):
    """A classical controller told its rig's facts (capacity, lamp calibration)."""
    facts = rig_facts(env)
    if controller == "do_nothing":
        c = DoNothing()
    elif controller == "privileged":
        c = Privileged(env, setpoints=setpoints, capacity_L=facts["capacity_L"])
    elif controller == "pid":
        c = PIDController(gains, capacity_L=facts["capacity_L"], lamp_par_W_m2=facts["lamp_par_W_m2"],
                          dt_h=env.unwrapped.dt_s / 3600.0)
    else:
        c = RuleBased(setpoints=setpoints, **facts)
    return c


def evaluate(arm, weights, split: str, smoke=False, actor=None, controller_fn=None, config=None, shield=True,
             env_hook=None, scenario_list=None) -> dict:
    """Evaluate one controller at one preference on a scenario set.

    ``actor`` (learners) has ``act``/``reset``; ``controller_fn(env)`` builds a
    classical controller for each episode's env. ``config`` overrides the rig and
    ``env_hook(env)`` applies a fault or shift (stress tests).
    """
    todo = scenario_list or (SMOKE_SCENARIOS if smoke else scenarios(split))
    episodes = []
    for year, doy, seed in todo:
        # evaluation never uses a training-time DR override; the scenario pins the year
        env = make_env(arm, seed, smoke, weights=weights, split="val", config=config, shield=shield)
        env.unwrapped.years = (year,)
        if env_hook is not None:
            env_hook(env)
        if actor is not None:
            act, reset = actor.act, actor.reset
        else:
            c = controller_fn(env)
            act, reset = c.act, c.reset
        episodes.append(run_episode(env, act, reset, year, doy, seed, weights))
    return summarise(episodes, weights)
