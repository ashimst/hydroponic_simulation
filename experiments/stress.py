"""Stage 4: zero-shot stress suite (and Stage 5's evaluation of robust training).

Every controller is evaluated, unchanged, under conditions it never trained on.
The C3/C4 metric is the margin over the tuned rules *at the same condition*
(difference of w*-scores; SCALE held at its nominal value), so a hard condition
is not mistaken for a bad controller. What each controller is told about a new
rig is fixed: its reservoir capacity and its lamp's PAR at the light sensor
(controller parameters a technician sets), nothing else.

Families and conditions (each on ``SCENARIOS``: every 4th weekly test-year start):

  sites      Pokhara (827 m), Biratnagar (72 m), Jumla (2,300 m): own weather and pressure
  scale      geometric rig scale x0.5, x2, x4 (``config.geometric_scale``)
  hardware   heater / cooler / lamp / inlet fan / pH-up absent (availability masking)
  physics    parameters 1.5x beyond the DR range edge (cover, infiltration, transmissivity,
             water alkalinity, tipburn, crop light use)
  sensors    noise x3, temperature drift +1 K/week, humidity sensor stuck from day 7,
             pH sensor +0.3 offset, camera offline all cycle
  actuators  heater at 50 %, fans at 50 %, cooler pad at 50 % effectiveness, dosing pulses x1.5
  shield_off the safety shield disabled
"""
from __future__ import annotations

import copy
import math

import gymnasium as gym
import numpy as np

from hydroponics_env import EnvConfig
from hydroponics_env.config import SiteConfig, geometric_scale, randomized_parameters
from hydroponics_env.sensors import ACTUATOR_NAMES

from . import registry
from .evaluate import evaluate, scenarios

def _stress_arms():
    """Stage 4: every tier-A and tier-B learner, plus the tuned classical controllers (the margin's reference)."""
    from . import registry
    return [a.name for a in registry.ARMS if a.tier in ("A", "B")] + ["rules_tuned", "pid_tuned"]


STRESS_ARMS = _stress_arms()
FAMILIES = ["sites", "scale", "hardware", "physics", "sensors", "actuators", "shield_off"]
SITES = {
    "pokhara": SiteConfig(name="pokhara", latitude_deg=28.21, longitude_deg=83.99, elevation_m=827.0),
    "biratnagar": SiteConfig(name="biratnagar", latitude_deg=26.45, longitude_deg=87.27, elevation_m=72.0),
    "jumla": SiteConfig(name="jumla", latitude_deg=29.27, longitude_deg=82.18, elevation_m=2300.0),
}
PHYSICS_EDGES = [("greenhouse", "cover_U_W_m2K", "hi"), ("greenhouse", "infiltration_ach", "hi"),
                 ("greenhouse", "transmissivity", "lo"), ("greenhouse", "transmissivity", "hi"),
                 ("reservoir", "source_alkalinity_meq_L", "hi"), ("quality", "tipburn_rate_per_h", "hi"),
                 ("crop", "c_eps", "lo")]


def stress_scenarios():
    return scenarios("test")[::4]


def _beyond(section, name, side):
    """1.5x the distance from nominal to the DR range edge, on the given side."""
    nominal = getattr(getattr(EnvConfig(), section), name)
    lo, hi = next((lo, hi) for s, n, lo, hi in randomized_parameters() if s == section and n == name)
    edge = hi if side == "hi" else lo
    v = nominal + 1.5 * (edge - nominal)
    return max(v, 1e-6) if name != "transmissivity" else min(max(v, 0.2), 0.95)


def _cfg(fn):
    cfg = EnvConfig()
    fn(cfg)
    return cfg


def _site_cfg(site):
    cfg = EnvConfig()
    cfg.site = copy.deepcopy(SITES[site])
    return cfg


def _mask(off):
    m = np.ones(len(ACTUATOR_NAMES), dtype=np.int8)
    for a in off:
        m[ACTUATOR_NAMES.index(a)] = 0
    return m


def _sensor_fault(kind):
    def fn(r, t_h, rng):
        r = dict(r)
        if kind == "noise3":
            for k, sd in (("temperature", 0.6), ("humidity", 4.0), ("pH", 0.06), ("EC", 0.06), ("co2", 40.0)):
                r[k] += rng.normal(0, sd)
        elif kind == "drift":
            r["temperature"] += t_h / (24 * 7)
        elif kind == "stuck_rh":
            if t_h < 7 * 24:
                fn.stuck = None
            else:
                if getattr(fn, "stuck", None) is None:
                    fn.stuck = r["humidity"]
                r["humidity"] = fn.stuck
        elif kind == "ph_offset":
            r["pH"] += 0.3
        return r
    return fn


def conditions(family):
    """[(name, config or None, env_hook or None, shield)]"""
    if family == "sites":
        return [(s, _site_cfg(s), None, True) for s in SITES]
    if family == "scale":
        return [(f"x{x:g}", geometric_scale(EnvConfig(), x), None, True) for x in (0.5, 2.0, 4.0)]
    if family == "hardware":
        sets = {"no_heater": ["heater"], "no_cooler": ["cooler"], "no_light": ["light"],
                "one_fan": ["inlet_fan"], "no_ph_up": ["ph_up"]}
        return [(n, None, (lambda m: lambda env: env.unwrapped.set_availability(m))(_mask(off)), True)
                for n, off in sets.items()]
    if family == "physics":
        out = []
        for sec, name, side in PHYSICS_EDGES:
            v = _beyond(sec, name, side)
            cfg = EnvConfig()
            setattr(getattr(cfg, sec), name, v)
            cfg.sim.domain_randomization = False
            out.append((f"{name}_{side}", cfg, None, True))
        return out
    if family == "sensors":
        out = [(k, None, (lambda f: lambda env: env.unwrapped.set_sensor_transform(f))(_sensor_fault(k)), True)
               for k in ("noise3", "drift", "stuck_rh", "ph_offset")]

        def camera_off(env):
            env.unwrapped.camera.dropout = True
        out.append(("camera_off", None, _OnReset(camera_off), True))
        return out
    if family == "actuators":
        return [("heater_50", _cfg(lambda c: setattr(c.actuators, "heater_power_W", 0.5 * c.actuators.heater_power_W)), None, True),
                ("fans_50", _cfg(lambda c: setattr(c.actuators, "fan_flow_m3h", 0.5 * c.actuators.fan_flow_m3h)), None, True),
                ("pad_50", _cfg(lambda c: setattr(c.actuators, "cooler_effectiveness", 0.5 * c.actuators.cooler_effectiveness)), None, True),
                ("dosing_150", _cfg(lambda c: [setattr(c.actuators, k, 1.5 * getattr(c.actuators, k))
                                               for k in ("dose_pulse_ml", "acid_pulse_ml", "base_pulse_ml")]), None, True)]
    if family == "shield_off":
        return [("shield_off", None, None, False)]
    raise ValueError(family)


class _OnReset:
    """Apply a hook after every reset (for state the env rebuilds at reset, e.g. the camera)."""

    def __init__(self, fn):
        self.fn = fn

    def __call__(self, env):
        u = env.unwrapped
        orig = u.reset
        fn = self.fn

        def reset(*a, **kw):
            out = orig(*a, **kw)
            fn(env)
            return out
        u.reset = reset


def _controller(arm, seed):
    a = registry.get(arm)
    if a.learns:
        from .agents import PolicyActor, load_model
        from .tasks import RESULTS
        path = RESULTS / a.stage / arm / f"seed_{seed}" / "model_best.zip"
        return a, {"actor": PolicyActor(a, load_model(a, path))}
    from .tasks import baseline_controller
    return a, {"controller_fn": baseline_controller(a)}


def run_family(arm, seed, family, smoke=False) -> dict:
    from .tasks import resolve_weights
    a, how = _controller(arm, seed) if not smoke else (registry.get(arm), None)
    if smoke and a.learns:
        from .agents import PolicyActor, build_model, make_training_env
        import tempfile
        m = build_model(a, make_training_env(a, seed, True, tempfile.mkdtemp(), weights=resolve_weights(a, True)),
                        seed, True)
        how = {"actor": PolicyActor(a, m)}
    elif smoke:
        from .tasks import baseline_controller
        how = {"controller_fn": baseline_controller(a, smoke=True)}
    w = resolve_weights(a, smoke)
    out = {}
    conds = conditions(family)[:1] if smoke else conditions(family)
    for name, cfg, hook, shield in conds:
        if family == "sites":
            from hydroponics_env.weather import site_csv
            if not site_csv(cfg.site.name).exists():
                out[name] = {"missing": f"weather file {site_csv(cfg.site.name).name} not fetched"}
                continue
        res = evaluate(a, w, "test", smoke=smoke, config=cfg, env_hook=hook, shield=shield,
                       scenario_list=None if smoke else list(stress_scenarios()), **how)
        out[name] = {k: v for k, v in res.items() if k != "episodes"} | {
            "episode_scores": [e["score"] for e in res["episodes"]],
            "episode_survived": [e["survived"] for e in res["episodes"]]}
        print(f"  stress {arm} seed {seed} {family}/{name}: score {res['score']:.3f} feasible {res['feasible']}")
    return {"arm": arm, "seed": seed, "family": family, "conditions": out}


# ---- Stage 5: wide domain randomisation ------------------------------------------------------
class WideRandomization(gym.Wrapper):
    """DR-wide: full parameter ranges (dr_scale 1) plus a random rig scale (x0.5-x2, log-uniform)
    and random actuator availability (heater, cooler, lamp, inlet fan each absent w.p. 0.1)."""

    OPTIONAL = ("heater", "cooler", "light", "inlet_fan")

    def __init__(self, env, seed=0):
        super().__init__(env)
        self.nominal = copy.deepcopy(env.unwrapped.base_config)
        self.rng = np.random.default_rng(seed + 7919)

    def reset(self, **kw):
        u = self.env.unwrapped
        x = math.exp(self.rng.uniform(math.log(0.5), math.log(2.0)))
        u.base_config = geometric_scale(self.nominal, x)
        u.set_availability(_mask([a for a in self.OPTIONAL if self.rng.random() < 0.1]))
        return self.env.reset(**kw)
