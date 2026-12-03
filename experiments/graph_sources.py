"""The three graph sources of the study (RESEARCH_DESIGN.md §6), derived and frozen.

    python -m experiments graphs mechanism    -> frozen/graphs/mechanism.json
    python -m experiments graphs causal_sim   -> frozen/graphs/causal_sim.json   (~10 min, all cores)
    python -m experiments graphs causal_data  -> frozen/graphs/causal_data.json  (PCMCI+, about a minute)
    python -m experiments graphs recovery     -> results/graphs/recovery.json
                                                 (PCMCI+ vs causal_sim, log length x dither)
    python -m experiments graphs compare    -> results/graphs/report.md

None of them uses the validation, test or hot years, or the transfer-test sites:
every trajectory is a training-year (2019-2021) Dhulikhel episode.

**mechanism.** The mechanism-informed graph (MIG): handcrafted from domain knowledge and
committed before any other graph existed (commit 2f71fab, 2026-12-01). Mapped mechanically onto
the study's twenty nodes:
  * actuator nodes renamed (a_inlet -> a_inlet_fan, a_exhaust -> a_exhaust_fan, a_water -> a_water_up);
  * the handcrafted graph had no outdoor-weather node, so its ``time`` node stood for the diurnal
    forcing. Its time -> air_temp and time -> humidity edges become weather -> air_temp and
    weather -> humidity, and the knowledge edge time -> weather is added (time -> light is kept).
No edge is taken from either causal graph.

**causal_sim.** The simulator causal graph: the direct effect of each source on each target over a horizon:
  1. Operating points: one per day (hour staggered across scenarios, so day and night are
     covered) of training-year episodes with domain-randomised physics, driven by the default
     rules, rules with random setpoints, and dithered rules (20 % of commands flipped).
  2. From each point, the recorded actions are replayed open-loop for 24 h (Euler, 60 s steps).
     For target node j, only j's own states are integrated; every other state follows the nominal
     trajectory, plus a sustained perturbation of the source (10 % of its operating range; an
     actuator is toggled for the first control step). The difference in j's observable is the
     *direct* effect of the source on j (without this, a long horizon gives an almost complete
     transitive closure).
  3. Effects are read at 1 control step, 1 h and 24 h and divided by a materiality scale per target
     (``MATERIALITY``): a control-relevant tolerance.
  4. An edge is material if its effect at some horizon reaches ``m`` (1) materiality units at
     >= ``q`` (10 %) of operating points; it is kept if its bootstrap frequency over operating points
     (B = 200) is >= 0.8. Edge counts over a sweep of m and q are reported.

**causal_data.** The data-derived causal graph, i.e. what a real rig could learn from its own logs: PCMCI+ (Runge 2020; ParCorr,
tau_max = 24 h, alpha = 0.01) on hourly-averaged noisy sensor readings and executed actuator
duty, from the default rules with dither (each actuator command flipped on 5 % of steps, under
the shield). No links into weather or time; contemporaneous actuator-sensor links are oriented
actuator -> sensor; links into actuators (the control law) are allowed while searching and
dropped from the graph. A node edge exists if any feature of the source links to any feature of
the target (lagged, or an oriented contemporaneous link).
"""
from __future__ import annotations

import copy
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from .policies import graph_structure as gs

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "graphs"
TRAIN_YEARS = (2019, 2020, 2021)

# ---------------------------------------------------------------- mechanism (MIG)
HANDCRAFTED_COMMIT = "2f71fab"
HANDCRAFTED_EDGES = [  # verbatim from 2f71fab:experiments/policies/graph.py (_CAUSAL)
    ("a_heater", "air_temp"), ("a_inlet", "air_temp"), ("a_exhaust", "air_temp"),
    ("a_cooler", "air_temp"), ("a_cooler", "humidity"), ("a_cooler", "co2"),
    ("a_inlet", "humidity"), ("a_exhaust", "humidity"), ("a_inlet", "co2"), ("a_exhaust", "co2"),
    ("a_light", "light"), ("a_light", "air_temp"),
    ("a_ph_up", "ph"), ("a_ph_down", "ph"), ("a_ec_up", "ec"), ("a_ec_up", "ph"),
    ("a_water", "reservoir"), ("a_water", "ec"), ("a_water", "ph"),
    ("time", "light"), ("time", "air_temp"), ("time", "humidity"),
    ("air_temp", "humidity"), ("air_temp", "water_temp"), ("air_temp", "plant"),
    ("humidity", "plant"), ("co2", "plant"), ("light", "plant"), ("light", "air_temp"),
    ("ph", "plant"), ("ec", "plant"), ("water_temp", "plant"),
    ("plant", "reservoir"), ("plant", "humidity"), ("plant", "co2"), ("plant", "ph"), ("plant", "ec"),
    ("reservoir", "ec"), ("reservoir", "ph"), ("reservoir", "plant"),
]
NODE_RENAME = {"a_inlet": "a_inlet_fan", "a_exhaust": "a_exhaust_fan", "a_water": "a_water_up"}
NODE_REMAP = {("time", "air_temp"): ("weather", "air_temp"), ("time", "humidity"): ("weather", "humidity")}


def derive_mechanism() -> dict:
    E = []
    for s, d in HANDCRAFTED_EDGES:
        s, d = NODE_RENAME.get(s, s), NODE_RENAME.get(d, d)
        s, d = NODE_REMAP.get((s, d), (s, d))
        E.append(gs.make_edge(s, d))
    E.append(gs.make_edge("time", "weather"))
    gs.validate(E)
    return {"source": "mechanism", "provenance": f"handcrafted mechanism-informed graph, commit {HANDCRAFTED_COMMIT} (2026-12-01)",
            "mapping": {"renamed": NODE_RENAME, "remapped": {f"{a}->{b}": f"{c}->{d}" for (a, b), (c, d)
                                                           in NODE_REMAP.items()}, "added": ["time->weather"]},
            "amendments": [], "n_edges": len(E), "edges": E}


# ---------------------------------------------------------------- causal_sim: operating points
DT_S = 900.0
SUB = 15                                   # Euler sub-steps of 60 s per control step
HORIZON_STEPS = 96                         # 24 h
MEASURE = {"step": 0, "1h": 3, "24h": 95}  # control-step index after which each horizon is read
PULSE = {"ph_up": 0, "ph_down": 1, "ec_up": 2, "water_up": 7}
HELD = {"inlet_fan": (3, 0), "exhaust_fan": (4, 1), "light": (5, 2), "heater": (6, 3), "cooler": (8, 4)}
SIM_SOURCES = [n for n, _ in gs.STATE_NODES] + ["weather"] + [gs.ACT_NODE[a] for a in gs.ACTUATOR_NAMES]


def _own_states():
    from hydroponics_env import dynamics as dyn
    return {"air_temp": [dyn.T_AIR, dyn.T_MASS], "humidity": [dyn.CHI], "co2": [dyn.CO2], "light": [],
            "ph": [dyn.ALK, dyn.PHOS], "ec": [dyn.NEC], "water_temp": [dyn.H_W], "reservoir": [dyn.VOL],
            "plant": [dyn.NSDW, dyn.SDW, dyn.HEALTH, dyn.GREEN]}


def _random_setpoints(rng):
    from controllers import RuleSetpoints
    return RuleSetpoints(heater_on_C=rng.uniform(8, 20), cooling_on_C=rng.uniform(22, 32),
                         evap_cool_on_C=rng.uniform(24, 34), dehumidify_on_rh=rng.uniform(75, 98),
                         supplement_below_par=rng.uniform(0, 150), ec_low=rng.uniform(0.5, 2.6),
                         ph_low=rng.uniform(4.8, 6.0), ph_high=rng.uniform(6.0, 7.6),
                         refill_fraction=rng.uniform(0.45, 0.9))


def _rules_env(seed, split="train"):
    from experiments import registry
    from experiments.envs import make_env
    return make_env(registry.get("rules_default"), seed, split=split)


def _episode(k: int, seed: int, policy: str, dither: float = 0.0, rng=None):
    """One training-year episode under the shield; returns the bare env's per-step records."""
    from controllers import RuleBased
    from experiments.envs import rig_facts
    env = _rules_env(seed + k)
    rng = rng or np.random.default_rng(seed + k)
    obs, _ = env.reset(seed=seed + k, options={"year": TRAIN_YEARS[k % 3], "start_doy": 15 + (27 * k) % 300})
    u = env.unwrapped
    sp = _random_setpoints(rng) if policy == "random_setpoints" else None
    ctrl = RuleBased(setpoints=sp, **rig_facts(env)) if sp else RuleBased(**rig_facts(env))
    recs, n = [], 0
    while True:
        a = np.asarray(ctrl.act(obs, n), dtype=np.int8)
        flip = rng.random(a.shape) < dither
        a = np.where(flip, 1 - a, a)
        state = {"x": list(u.x), "t_h": u.t_h, "pH": u.model.pH}
        obs, _, te, tr, info = env.step(a)
        executed = np.array([info[f"act_{nm}"] for nm in gs.ACTUATOR_NAMES], dtype=np.int8)
        recs.append({**state, "act": executed, "obs": np.asarray(obs, dtype=np.float32)})
        n += 1
        if te or tr:
            break
    return {"cfg": copy.deepcopy(u.cfg), "model": copy.deepcopy(u.model), "weather": copy.deepcopy(u.weather),
            "recs": recs}


# ---------------------------------------------------------------- causal_sim: direct effects
class _Point:
    """Nominal open-loop replay from one operating point and the partial (one-target) replays."""

    def __init__(self, ep, i0, deltas):
        from hydroponics_env import dynamics as dyn
        from hydroponics_env.quality import QualityTracker
        self.dyn, self.cfg, self.weather = dyn, ep["cfg"], ep["weather"]
        self.model = copy.deepcopy(ep["model"])
        self.quality = QualityTracker(self.cfg.quality)
        r0 = ep["recs"][i0]
        self.x0, self.t0 = list(r0["x"]), r0["t_h"]
        self.model.pH = r0["pH"]
        self.actions = [ep["recs"][i0 + k]["act"] for k in range(HORIZON_STEPS)]
        self.deltas = deltas
        self.h = DT_S / SUB
        self._nominal()

    def _held(self, a):
        return [float(a[3]), float(a[4]), float(a[5]), float(a[6]), float(a[8])]

    def _pulse(self, xm, a):
        from hydroponics_env import reservoir
        d = self.dyn
        if not (a[0] or a[1] or a[2] or a[7]):
            return xm
        tank = {"V": xm[d.VOL], "N": xm[d.NEC], "P": xm[d.PHOS], "ALK": xm[d.ALK], "H": xm[d.H_W]}
        tank, _, _ = reservoir.apply_pulses(self.cfg.reservoir, self.cfg.actuators, tank, a[0], a[1], a[2], a[7],
                                            self.weather.soil_temp)
        xm = list(xm)
        xm[d.VOL], xm[d.NEC], xm[d.PHOS], xm[d.ALK], xm[d.H_W] = tank["V"], tank["N"], tank["P"], tank["ALK"], tank["H"]
        return xm

    def _w(self, t, wmod=None):
        w = self.weather.at(t)
        return wmod(w) if wmod else w

    def _nominal(self):
        d, m = self.dyn, self.model
        x = list(self.x0)
        self.pre, self.sub = [], []
        for k in range(HORIZON_STEPS):
            self.pre.append(list(x))
            a = self.actions[k]
            x = d.clip(self._pulse(x, a))
            held = self._held(a)
            row = []
            for s in range(SUB):
                row.append(list(x))
                t = self.t0 + (k * DT_S + s * self.h) / 3600.0
                dx, _ = m.derivatives(x, held, self._w(t), m.solve_ph(x))
                x = d.clip([a_ + self.h * b for a_, b in zip(x, dx)])
            self.sub.append(row)
        self.pre.append(list(x))

    def observe(self, xm, held, w):
        """Every target's observable(s) at a mixed state."""
        d, m, c = self.dyn, self.model, self.cfg.crop
        pH = m.solve_ph(xm)
        _, g = m.derivatives(xm, held, w, pH, True)
        ca = self.quality.ca_supply(g["E_leaf_kg_m2s"], g["rh"], g["EC"])["supply"]
        dw_g = (xm[d.NSDW] + xm[d.SDW]) * c.crop_area_m2 / max(c.n_plants, 1) * 1000.0
        return {"air_temp": [xm[d.T_AIR]], "humidity": [g["rh"]], "co2": [m.sp.co2_ppm(xm[d.CO2])],
                "light": [g["par"]], "ph": [pH], "ec": [g["EC"]], "water_temp": [g["water_temp"]],
                "reservoir": [xm[d.VOL]], "plant": [dw_g, xm[d.HEALTH], xm[d.GREEN], ca, g["stress"]]}

    # -- source perturbations -------------------------------------------------------------------
    def _offset(self, src, target):
        """(state offset function, weather modifier, actuator flip) for a sustained perturbation of ``src``."""
        d, D = self.dyn, self.deltas
        own_t = set(_own_states()[target])
        if src.startswith("a_"):
            name = src[2:]
            return None, None, name
        if src == "weather":
            return None, (lambda w: (w[0] + D["T_out"], min(w[1] + D["RH_out"], 100.0), w[2], w[3], w[4])), None
        if src == "light":
            return None, (lambda w: (w[0], w[1], w[2] + D["solar"], w[3], w[4])), None
        from hydroponics_env.site import CP_WATER
        beta = self._beta

        def f(xm):
            xm = list(xm)
            if src == "air_temp":
                xm[d.T_AIR] += D["T_air"]
                xm[d.T_MASS] += D["T_air"]
            elif src == "humidity":
                xm[d.CHI] += D["chi"]
            elif src == "co2":
                xm[d.CO2] += D["co2"]
            elif src == "ph":
                xm[d.ALK] += beta * D["pH"]
            elif src == "ec":
                xm[d.NEC] += D["EC"] * self.x0[d.VOL]
            elif src == "water_temp":
                xm[d.H_W] += CP_WATER * max(xm[d.VOL], 1e-3) * D["T_w"]
            elif src == "reservoir":
                V = max(xm[d.VOL], 1e-3)
                Vp = max(V - D["V"], 1.0)
                xm[d.VOL] = Vp
                if d.H_W not in own_t:
                    xm[d.H_W] *= Vp / V                       # same solution temperature, less water
            elif src == "plant":
                xm[d.NSDW] += D["nsdw"]
                xm[d.SDW] += D["sdw"]
            return xm
        return f, None, None

    @property
    def _beta(self):
        from hydroponics_env import reservoir
        d = self.dyn
        if not hasattr(self, "_b"):
            self._b = reservoir.buffer_capacity(self.model.pH, self.x0[d.PHOS], self.x0[d.VOL],
                                                self.model.co2_dissolved_M(self.x0))
        return self._b

    def _mix(self, base, own, xj, f):
        xm = list(base)
        for i, v in zip(own, xj):
            xm[i] = v
        return f(xm) if f else xm

    def nominal_obs(self):
        out = {}
        for hz, k in MEASURE.items():
            out[hz] = self.observe(self.pre[k + 1], self._held(self.actions[k]),
                                   self.weather.at(self.t0 + (k + 1) * DT_S / 3600.0))
        out["t0"] = self.observe(self.pre[0], self._held(self.actions[0]), self.weather.at(self.t0))
        return out

    def partial(self, src, target):
        """Observables of ``target`` at each horizon under a sustained perturbation of ``src``."""
        d, m = self.dyn, self.model
        own = _own_states()[target]
        f, wmod, act = self._offset(src, target)
        xj = [self.x0[i] for i in own]
        if src == "reservoir" and d.H_W in own:
            V = max(self.x0[d.VOL], 1e-3)
            xj[own.index(d.H_W)] *= max(V - self.deltas["V"], 1.0) / V
        out = {}
        last = max(MEASURE.values())
        for k in range(last + 1):
            a = np.array(self.actions[k])
            if act is not None and k == 0:
                idx = PULSE.get(act, HELD.get(act, (None,))[0])
                a[idx] = 1 - a[idx]
            held = self._held(a)
            if own:
                xm = d.clip(self._pulse(self._mix(self.pre[k], own, xj, f), a))
                xj = [xm[i] for i in own]
                for s in range(SUB):
                    xm = self._mix(self.sub[k][s], own, xj, f)
                    t = self.t0 + (k * DT_S + s * self.h) / 3600.0
                    dx, _ = m.derivatives(xm, held, self._w(t, wmod), m.solve_ph(xm))
                    xn = d.clip(self._mix(self.sub[k][s], own, [v + self.h * dx[i] for v, i in zip(xj, own)], None))
                    xj = [xn[i] for i in own]
            for hz, kk in MEASURE.items():
                if kk == k:
                    xm = self._mix(self.pre[k + 1], own, xj, f)
                    out[hz] = self.observe(xm, held, self._w(self.t0 + (k + 1) * DT_S / 3600.0, wmod))[target]
        return out


def _point_effects(args):
    """Worker: raw |direct effects| of every source on every target at each horizon, for one episode's points."""
    ep, idxs, deltas = args
    rows = []
    for i0 in idxs:
        p = _Point(ep, i0, deltas)
        nom = p.nominal_obs()
        eff = {}
        for tgt in gs.TARGET_NODES:
            for src in SIM_SOURCES:
                if src == tgt:
                    continue
                po = p.partial(src, tgt)
                eff[f"{src}->{tgt}"] = {hz: [abs(a - b) for a, b in zip(po[hz], nom[hz][tgt])] for hz in MEASURE}
        rows.append({"progress": float(i0 / len(ep["recs"])), "hour": float(p.t0 % 24),
                     "dw_g_t0": nom["t0"]["plant"][0], "dw_g_24h": nom["24h"]["plant"][0], "effects": eff})
    return rows


def _ranges(episodes):
    """10 % of the p5-p95 operating range of every perturbed quantity (over all recorded states)."""
    from hydroponics_env import dynamics as dyn, reservoir
    from hydroponics_env.site import CP_WATER
    X = np.array([r["x"] for ep in episodes for r in ep["recs"]])
    pH = np.array([r["pH"] for ep in episodes for r in ep["recs"]])
    W = np.array([ep["weather"].at(r["t_h"]) for ep in episodes for r in ep["recs"][::4]])
    span = lambda v: float(np.percentile(v, 95) - np.percentile(v, 5))  # noqa: E731
    V = np.maximum(X[:, dyn.VOL], 1.0)
    _ = reservoir
    return {"T_air": 0.1 * span(X[:, dyn.T_AIR]), "chi": 0.1 * span(X[:, dyn.CHI]), "co2": 0.1 * span(X[:, dyn.CO2]),
            "pH": 0.1 * span(pH), "EC": 0.1 * span(X[:, dyn.NEC] / V),
            "T_w": 0.1 * span(X[:, dyn.H_W] / (CP_WATER * V)), "V": 0.1 * span(X[:, dyn.VOL]),
            "nsdw": 0.1 * span(X[:, dyn.NSDW]), "sdw": 0.1 * span(X[:, dyn.SDW]),
            "T_out": 0.1 * span(W[:, 0]), "RH_out": 0.1 * span(W[:, 1]), "solar": 0.1 * span(W[:, 2])}


# Materiality scale of each target observable (control-relevant tolerance); plant's growth scale is
# set from the data: 10 % of the median mid-cycle daily dry-weight gain per plant.
MATERIALITY = {"air_temp": [0.5], "humidity": [5.0], "co2": [50.0], "light": [25.0], "ph": [0.1], "ec": [0.1],
               "water_temp": [0.5], "reservoir": None, "plant": [None, 0.02, 0.02, 0.05, 0.05]}
MATERIAL, FRACTION, STABLE, N_BOOT = 1.0, 0.10, 0.8, 200


def simulate_effects(n_scenarios=12, seed=0, workers=None) -> dict:
    policies = ["rules", "random_setpoints", "dithered"]
    eps = []
    for k in range(n_scenarios):
        pol = policies[k % 3]
        eps.append(_episode(k, seed, "random_setpoints" if pol != "rules" else "rules",
                            dither=0.2 if pol == "dithered" else 0.0))
    deltas = _ranges(eps)
    jobs = []
    for k, ep in enumerate(eps):
        n = len(ep["recs"])
        first = 96 + (8 * k) % 96                              # staggered hour of day
        idxs = list(range(first, n - HORIZON_STEPS - 1, 96))
        jobs.append((ep, idxs, deltas))
    workers = workers or max(1, min(len(jobs), (os.cpu_count() or 2) - 2))
    with ProcessPoolExecutor(workers) as ex:
        rows = [r for rs in ex.map(_point_effects, jobs) for r in rs]
    cap = eps[0]["cfg"].reservoir.capacity_L
    return {"deltas": deltas, "rows": rows, "capacity_L": cap, "n_scenarios": n_scenarios, "seed": seed}


def _scales(raw):
    mid = [r["dw_g_24h"] - r["dw_g_t0"] for r in raw["rows"] if 0.4 <= r["progress"] <= 0.6]
    g = 0.1 * float(np.median(mid)) if mid else 0.01
    sc = dict(MATERIALITY)
    sc["reservoir"] = [0.02 * raw["capacity_L"]]
    sc["plant"] = [g] + MATERIALITY["plant"][1:]
    return sc


def effect_tensor(raw):
    """e[pair][horizon] -> array over points of max-component |effect| / materiality."""
    sc = _scales(raw)
    pairs = list(raw["rows"][0]["effects"])
    E = {}
    for pr in pairs:
        tgt = pr.split("->")[1]
        E[pr] = {hz: np.array([max(v / s for v, s in zip(r["effects"][pr][hz], sc[tgt])) for r in raw["rows"]])
                 for hz in MEASURE}
    return E, sc


def edges_from_effects(E, material=MATERIAL, fraction=FRACTION, idx=None):
    out = []
    for pr, by_h in E.items():
        e = np.max(np.stack([by_h[h] for h in MEASURE]), axis=0)
        e = e if idx is None else e[idx]
        if np.mean(e >= material) >= fraction:
            out.append(pr)
    return out


def derive_causal_sim(raw=None, n_boot=N_BOOT, seed=0) -> dict:
    raw = raw or simulate_effects(seed=seed)
    E, sc = effect_tensor(raw)
    n = len(raw["rows"])
    rng = np.random.default_rng(seed)
    freq = {pr: 0 for pr in E}
    for _ in range(n_boot):
        for pr in edges_from_effects(E, idx=rng.integers(n, size=n)):
            freq[pr] += 1
    freq = {pr: c / n_boot for pr, c in freq.items()}
    edges = []
    for pr, f in freq.items():
        if f < STABLE:
            continue
        s, d = pr.split("->")
        shortest = next(h for h in MEASURE if np.mean(E[pr][h] >= MATERIAL) >= FRACTION) \
            if any(np.mean(E[pr][h] >= MATERIAL) >= FRACTION for h in MEASURE) else "24h"
        all_e = np.max(np.stack([E[pr][h] for h in MEASURE]), axis=0)
        edges.append(gs.make_edge(s, d, bootstrap_freq=round(f, 3), horizon=shortest,
                                  mu_star=round(float(np.mean(all_e)), 3), sigma=round(float(np.std(all_e)), 3),
                                  frac_material=round(float(np.mean(all_e >= MATERIAL)), 3)))
    edges += [gs.make_edge(s, d, knowledge=True) for s, d in gs.KNOWLEDGE_EDGES]
    gs.validate(edges)
    sweep = {f"m{m}_q{q}": len(edges_from_effects(E, m, q)) + len(gs.KNOWLEDGE_EDGES)
             for m in (0.5, 1.0, 2.0) for q in (0.05, 0.10, 0.25)}
    stats = {pr: {"freq": freq[pr], "frac": {h: round(float(np.mean(E[pr][h] >= MATERIAL)), 3) for h in MEASURE},
                  "median": {h: round(float(np.median(E[pr][h])), 3) for h in MEASURE}} for pr in E}
    return {"source": "causal_sim", "method": __doc__.split("**causal_sim.**")[1].split("**causal_data.**")[0].strip(),
            "material": MATERIAL, "fraction": FRACTION, "stable": STABLE, "n_boot": n_boot,
            "n_points": n, "n_scenarios": raw["n_scenarios"], "materiality_scales": sc, "deltas": raw["deltas"],
            "n_edges": len(edges), "edges": edges, "threshold_sweep": sweep, "pair_stats": stats}


# ---------------------------------------------------------------- causal_data (PCMCI+)
FEATURES = {n: feats for n, feats in gs.STATE_NODES}
FEATURES["plant"] = ["pixel_area", "greenness", "health_index", "tipburn_index"]
FEATURES["light"] = ["ldr"]
EXO_FEATURES = {"weather": ["outdoor_temperature", "outdoor_humidity"], "time": ["hour_sin", "hour_cos", "crop_progress"]}


def rig_logs(cycles: int, dither: float, seed: int = 1000) -> list[dict]:
    """Hourly logs (noisy readings, executed duty) of ``cycles`` dithered default-rules training episodes."""
    from hydroponics_env.sensors import OBS_NAMES
    col = {n: i for i, n in enumerate(OBS_NAMES)}
    logs = []
    for k in range(cycles):
        ep = _episode(k, seed, "rules", dither=dither, rng=np.random.default_rng(seed + 7 * k))
        T = len(ep["recs"]) // 4
        obs = np.array([r["obs"] for r in ep["recs"][:4 * T]]).reshape(T, 4, -1).mean(1)
        act = np.array([r["act"] for r in ep["recs"][:4 * T]], dtype=float).reshape(T, 4, -1).mean(1)
        series, names = [], []
        for node, feats in {**FEATURES, **EXO_FEATURES}.items():
            for f in feats:
                series.append(obs[:, col[f]])
                names.append((node, f))
        for j, a in enumerate(gs.ACTUATOR_NAMES):
            series.append(act[:, j])
            names.append((gs.ACT_NODE[a], a))
        logs.append({"data": np.stack(series, 1), "names": names})
    return logs


def pcmci_graph(logs, tau_max=24, alpha=0.01) -> dict:
    from tigramite import data_processing as pp
    from tigramite.independence_tests.parcorr import ParCorr
    from tigramite.pcmci import PCMCI
    names = logs[0]["names"]
    gap = np.full((tau_max + 1, len(names)), 999.0)
    X = np.concatenate(sum([[lg["data"], gap] for lg in logs], [])[:-1])
    X = X + 0.0
    # tiny jitter on constant columns (e.g. an actuator never used) keeps partial correlations defined
    const = np.nanstd(np.where(X == 999.0, np.nan, X), axis=0) < 1e-9
    rng = np.random.default_rng(0)
    X[:, const] += np.where(X[:, const] == 999.0, 0.0, 1e-6 * rng.standard_normal((len(X), int(const.sum()))))
    df = pp.DataFrame(X, var_names=[f"{n}:{f}" for n, f in names], missing_flag=999.0)
    kind = [gs.KIND[n] for n, _ in names]
    N = len(names)
    assumptions = {}
    for j in range(N):
        if kind[j] == "exogenous":
            assumptions[j] = {}
            continue
        aj = {}
        for i in range(N):
            for tau in range(0, tau_max + 1):
                if tau == 0 and i == j:
                    continue
                if tau == 0:
                    # "-?>": may exist, oriented if it does ("-->" would force the link without a test)
                    if kind[i] == "actuator" and kind[j] != "actuator":
                        aj[(i, 0)] = "-?>"
                    elif kind[j] == "actuator" and kind[i] != "actuator":
                        continue                               # actuator -> sensor orientation only
                    elif kind[i] == "exogenous":
                        aj[(i, 0)] = "-?>"
                    else:
                        aj[(i, 0)] = "o?o"
                else:
                    aj[(i, -tau)] = "-?>"
        assumptions[j] = aj
    pcmci = PCMCI(dataframe=df, cond_ind_test=ParCorr(significance="analytic"), verbosity=0)
    res = pcmci.run_pcmciplus(tau_min=0, tau_max=tau_max, pc_alpha=alpha, link_assumptions=assumptions)
    G = res["graph"]
    node_edges = set()
    links = []
    for i in range(N):
        for j in range(N):
            for tau in range(tau_max + 1):
                g = G[i, j, tau]
                if g == "-->" and names[i][0] != names[j][0]:
                    links.append((names[i][1], names[j][1], tau))
                    s, d = names[i][0], names[j][0]
                    if gs.KIND[d] in ("actuator", "exogenous"):
                        continue
                    node_edges.add((s, d))
    E = [gs.make_edge(s, d) for s, d in sorted(node_edges)]
    E += [gs.make_edge(s, d, knowledge=True) for s, d in gs.KNOWLEDGE_EDGES if (s, d) not in node_edges]
    gs.validate(E)
    return {"edges": E, "n_feature_links": len(links), "feature_links": links[:2000]}


def derive_causal_data(cycles=2, dither=0.05, seed=1000) -> dict:
    g = pcmci_graph(rig_logs(cycles, dither, seed))
    return {"source": "causal_data", "method": __doc__.split("**causal_data.**")[1].strip(), "cycles": cycles, "dither": dither,
            "seed": seed, "tau_max_h": 24, "alpha": 0.01, "n_edges": len(g["edges"]), **g}


def recovery(cycles=(1, 2, 4), dithers=(0.0, 0.02, 0.05), seed=2000) -> dict:
    """How well PCMCI+ on rig logs recovers the simulator causal graph, by log length and dither."""
    sim = gs.load("causal_sim")["edges"]
    out = {}
    for dth in dithers:
        logs = rig_logs(max(cycles), dth, seed)
        for c in cycles:
            g = pcmci_graph(logs[:c])
            out[f"cycles{c}_dither{dth}"] = gs.structural_distance(g["edges"], sim)
            print(c, dth, out[f"cycles{c}_dither{dth}"], flush=True)
    return out


# ---------------------------------------------------------------- comparison report
def compare() -> str:
    srcs = {s: gs.edges(s) for s in gs.SOURCES}
    L = ["# Graph sources: structural comparison", "",
         "| Graph | Edges | Density | Mean actuator reach, L=2 (of 20 nodes) | Mean actuator reach, L=3 |", "|---|---|---|---|---|"]
    for s, E in [*srcs.items(), ("complete", gs.edges("complete"))]:
        r2 = np.mean([len(v) for v in gs.actuator_reach(E, 2).values()])
        r3 = np.mean([len(v) for v in gs.actuator_reach(E, 3).values()])
        L.append(f"| {s} | {len(E)} | {len(E) / (gs.N_NODES * (gs.N_NODES - 1)):.3f} | {r2:.1f} | {r3:.1f} |")
    L += ["", "| A vs B | SHD | Precision of A | Recall of B | Common |", "|---|---|---|---|---|"]
    names = list(srcs)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            d = gs.structural_distance(srcs[a], srcs[b])
            L.append(f"| {a} vs {b} | {d['shd']} | {d['precision']:.2f} | {d['recall']:.2f} | {d['common']} |")
    L += ["", "## Edges unique to each graph", ""]
    sets = {s: {(e["src"], e["dst"]) for e in E} for s, E in srcs.items()}
    for s in names:
        others = set().union(*[sets[o] for o in names if o != s])
        uniq = sorted(sets[s] - others)
        L.append(f"- **{s}** ({len(uniq)}): " + ", ".join(f"{a}→{b}" for a, b in uniq))
    L += ["", "## Slow mechanisms (expected in causal_sim at 24 h)", ""]
    for pr in [("plant", "reservoir"), ("plant", "ph"), ("plant", "ec"), ("reservoir", "ec")]:
        L.append(f"- {pr[0]}→{pr[1]}: " + ", ".join(f"{s} {'yes' if pr in sets[s] else 'no'}" for s in names))
    sim = gs.load("causal_sim")
    L += ["", "## causal_sim: threshold sweep (edge count, knowledge edges included)", "",
          "| m \\ q | 0.05 | 0.10 | 0.25 |", "|---|---|---|---|"]
    for m in (0.5, 1.0, 2.0):
        L.append(f"| {m} | " + " | ".join(str(sim["threshold_sweep"][f"m{m}_q{q}"]) for q in (0.05, 0.10, 0.25)) + " |")
    rec = OUT / "recovery.json"
    if rec.exists():
        L += ["", "## PCMCI+ recovery of the causal_sim graph", "", "| Logs | SHD | Precision | Recall |", "|---|---|---|---|"]
        for k, v in json.loads(rec.read_text(encoding="utf-8")).items():
            L.append(f"| {k} | {v['shd']} | {v['precision']:.2f} | {v['recall']:.2f} |")
    text = "\n".join(L) + "\n"
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "report.md").write_text(text, encoding="utf-8")
    return text


def _write(path: Path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1, default=float), encoding="utf-8")
    print("wrote", path)


def main(what: str):
    if what == "mechanism":
        _write(gs.GRAPHS / "mechanism.json", derive_mechanism())
    elif what == "causal_sim":
        raw = simulate_effects()
        _write(gs.CACHE / "causal_sim_raw.json", raw)
        _write(gs.GRAPHS / "causal_sim.json", derive_causal_sim(raw))
    elif what == "causal_data":
        _write(gs.GRAPHS / "causal_data.json", derive_causal_data())
    elif what == "recovery":
        _write(OUT / "recovery.json", recovery())
    elif what == "compare":
        compare()
        print("wrote", OUT / "report.md")
    else:
        raise ValueError(what)
