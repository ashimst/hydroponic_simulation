"""Tuned-rules front: the rule controller over a grid of setpoints.

RL has to beat *tuned* rules, not just the defaults, so the reward-selection
stage evaluates 72 setpoint combinations (heater setpoint x lamp window x EC
target x evaporative-cooler threshold) plus the defaults on the grid scenarios.
``rules_tuned`` in the benchmark is the grid point that scores best under w*.
"""
from __future__ import annotations

import itertools
from concurrent.futures import ProcessPoolExecutor

from controllers import RuleSetpoints

from . import registry
from .evaluate import evaluate_point

HEATER_ON_C = (12.0, 14.0, 16.0, 18.0)
LIGHT_WINDOWS = ((0.0, 0.0), (6.0, 18.0), (4.0, 22.0))       # off, 12 h, 18 h
EC_LOW = (1.1, 1.6)
EVAP_COOL_ON_C = (27.0, 30.0, 99.0)                         # early, late, never


def grid(smoke=False) -> list[RuleSetpoints]:
    points = [RuleSetpoints()]                                   # defaults first
    for h, (l0, l1), ec, cool in itertools.product(HEATER_ON_C, LIGHT_WINDOWS, EC_LOW, EVAP_COOL_ON_C):
        points.append(RuleSetpoints(heater_on_C=h, light_start_h=l0, light_end_h=l1, ec_low=ec,
                                    evap_cool_on_C=cool))
    return points[:3] if smoke else points


def _one(args):
    sp, weights, smoke, full = args
    arm = registry.get("rules_grid")
    res = evaluate_point(arm, weights, smoke=smoke, setpoints=sp, grid=not full)
    res.pop("episodes")
    return {"setpoints": sp.as_dict(), **res}


def run(weights, smoke=False, jobs=1) -> list[dict]:
    tasks = [(sp, weights, smoke, False) for sp in grid(smoke)]
    if jobs > 1:
        with ProcessPoolExecutor(jobs) as ex:
            return list(ex.map(_one, tasks))
    return [_one(t) for t in tasks]


def best_under(points: list[dict], weights) -> dict:
    """Highest w*-score among feasible grid points (falls back to all points)."""
    from .evaluate import score
    pool = [p for p in points if p["feasible"]] or points
    return max(pool, key=lambda p: score(p["mean"], weights))
