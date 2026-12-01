"""PID baseline: identify each loop, tune it with SIMC rules, then refine against w*.

    python -m experiments pid-tune [--jobs 6] [--generations 25]

Writes results/benchmark/pid/tuning.json (every number below) and tuning.md (the
write-up). Nothing here touches the held-out year: identification and tuning use
the training years only.

1. **Identification (open-loop step tests in the simulator).** From a fixed state,
   the run with the actuator stepped on is compared against the same run with it
   off (same seed, same weather), so weather drift cancels.
   * Thermal loops (heater, vents, evaporative cooler) are fitted as first order
     plus dead time (FOPDT): K, tau, theta.
   * Chemical, water and light loops are integrating: slope k' per hour at full duty.
2. **SIMC tuning (Skogestad 2003).** With closed-loop time constant tau_c:
   * FOPDT:       Kc = tau / (K (tau_c + theta)),  Ti = min(tau, 4 (tau_c + theta))
   * integrating: Kc = 1 / (k' (tau_c + theta)),   Ti = 4 (tau_c + theta)
   * theta includes half a control step (sampling) plus the time-proportioning delay.
   * tau_c = theta for the thermal loops (SIMC's "tight but robust" choice); 1 h for
     pH and EC (noisy sensors, chemical overshoot is costly); 0.5 h for the level;
     3 h for the light integral.
3. **Refinement.** CMA-ES over setpoints and one log-gain multiplier per loop,
   starting from SIMC, maximising the w* score on 12 training-year scenarios with
   crop loss as a hard constraint.
"""
from __future__ import annotations

import json
import math
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

from controllers import PIDController, PIDGains

from .envs import make_env, weather_split
from .evaluate import run_episode, score, summarise
from . import registry

OUT = Path("results/benchmark/pid")
DT_H = 0.25
TUNE_SCENARIOS = [(15 + 30 * k, 3000) for k in range(12)]     # a training year, its own seeds
SETPOINT_BOUNDS = {"T_heat": (12.0, 20.0), "T_vent": (21.0, 30.0), "T_evap": (23.0, 32.0), "rh_max": (75.0, 95.0),
                   "ec_sp": (1.0, 2.2), "ph_sp": (5.5, 6.3), "ph_band": (0.05, 0.4), "dli_sp": (6.0, 22.0),
                   "level_sp": (0.6, 0.95)}
GAIN_GROUPS = {"heat": ("heat_kp",), "vent": ("vent_kp", "rh_kp"), "evap": ("evap_kp",), "ec": ("ec_kp",),
               "ph": ("ph_kp",), "dli": ("dli_kp",)}
LOG2_GAIN = 2.0                                                # multipliers in [1/4, 4]


# ---- 1. identification ----------------------------------------------------------------------
def _run(doy, hour, actuator, on, hours, warm_h=2.0, seed=3000):
    """True-state trajectory after stepping ``actuator`` on (or not) at ``hour`` of day ``doy``."""
    from hydroponics_env.sensors import ACTUATOR_NAMES
    env = make_env(registry.get("rule_based"), seed, train=False)
    year = weather_split()[0][-1]
    env.reset(seed=seed, options={"start_doy": doy, "year": year})
    base = np.zeros(len(ACTUATOR_NAMES), dtype=np.int8)
    k = [ACTUATOR_NAMES.index(a) for a in actuator.split("+")]
    t, traj = 6.0, []
    while t < hour - warm_h:                       # episodes start at 06:00
        env.step(base)
        t += DT_H
    for _ in range(int(warm_h / DT_H)):
        env.step(base)
    for _ in range(int(hours / DT_H)):
        a = base.copy()
        a[k] = 1 if on else 0
        _, _, _, _, info = env.step(a)
        traj.append(info)
    return traj


def _response(doy, hour, actuator, key, hours):
    on = _run(doy, hour, actuator, True, hours)
    off = _run(doy, hour, actuator, False, hours)
    y = np.array([a[key] - b[key] for a, b in zip(on, off)])
    return np.arange(1, len(y) + 1) * DT_H, y


def fit_fopdt(t, y):
    """Least-squares K, tau, theta for y = K (1 - exp(-(t - theta)/tau)), t > theta."""
    from scipy.optimize import curve_fit
    best = None
    for theta in np.arange(0.0, 1.01, 0.05):
        f = lambda tt, K, tau, th=theta: np.where(tt > th, K * (1 - np.exp(-(tt - th) / np.maximum(tau, 1e-3))), 0.0)
        try:
            (K, tau), _ = curve_fit(f, t, y, p0=(y[-1], 0.5), bounds=([-50, 0.01], [50, 24]))
        except RuntimeError:
            continue
        err = float(np.mean((f(t, K, tau) - y) ** 2))
        if best is None or err < best[0]:
            best = (err, float(K), float(tau), float(theta))
    return {"K": best[1], "tau_h": best[2], "theta_h": best[3], "rmse": math.sqrt(best[0])}


def fit_integrating(t, y):
    """Slope k' (units per hour at full duty) and dead time from a ramp."""
    theta = float(t[np.argmax(np.abs(y) > 0.1 * np.abs(y[-1]))] - DT_H) if np.any(y) else 0.0
    m = t > theta
    k = float(np.polyfit(t[m], y[m], 1)[0])
    return {"k_per_h": k, "theta_h": max(theta, 0.0)}


def identify(hot_doy):
    tests = {
        "heat": ("heater", 15, 22.0, "temperature", 6.0, "fopdt"),          # winter night
        "vent": ("inlet_fan+exhaust_fan", hot_doy, 11.0, "temperature", 4.0, "fopdt"),   # hot midday
        "evap": ("cooler", hot_doy, 11.0, "temperature", 4.0, "fopdt"),
        "ec": ("ec_up", 60, 9.0, "EC", 2.0, "int"),
        "ph": ("ph_down", 60, 9.0, "pH", 1.0, "int"),
        "level": ("water_up", 60, 9.0, "volume_L", 1.0, "int"),
        "dli": ("light", 15, 22.0, "dli_mol", 4.0, "int"),
    }
    ident = {}
    for loop, (act, doy, hour, key, hours, kind) in tests.items():
        t, y = _response(doy, hour, act, key, hours)
        ident[loop] = {"actuator": act, "measured": key, "start_doy": doy, "hour": hour,
                       **(fit_fopdt(t, y) if kind == "fopdt" else fit_integrating(t, y))}
        print(f"  identified {loop}: {ident[loop]}")
    return ident


# ---- 2. SIMC ---------------------------------------------------------------------------------
TAU_C = {"ec": 1.0, "ph": 1.0, "level": 0.5, "dli": 3.0}


def simc(ident, capacity_L=60.0):
    g = {}
    out = {}
    for loop, p in ident.items():
        theta = p["theta_h"] + DT_H / 2 + DT_H / 2          # sampling + time-proportioning delay
        tc = TAU_C.get(loop, theta)
        if "K" in p:
            K = abs(p["K"])
            kc, ti = p["tau_h"] / (K * (tc + theta)), min(p["tau_h"], 4 * (tc + theta))
        else:
            k = abs(p["k_per_h"]) / (capacity_L if loop == "level" else 1.0)
            kc, ti = 1.0 / (k * (tc + theta)), 4 * (tc + theta)
        out[loop] = {"theta_eff_h": theta, "tau_c_h": tc, "Kc": kc, "Ti_h": ti}
    g.update(heat_kp=out["heat"]["Kc"], heat_ti=out["heat"]["Ti_h"],
             vent_kp=out["vent"]["Kc"], vent_ti=out["vent"]["Ti_h"],
             evap_kp=out["evap"]["Kc"], evap_ti=out["evap"]["Ti_h"],
             ec_kp=out["ec"]["Kc"], ec_ti=out["ec"]["Ti_h"],
             ph_kp=out["ph"]["Kc"], ph_ti=out["ph"]["Ti_h"],
             level_kp=out["level"]["Kc"], dli_kp=out["dli"]["Kc"], dli_ti=out["dli"]["Ti_h"])
    return replace(PIDGains(), **g), out


# ---- 3. refinement ---------------------------------------------------------------------------
def _decode(x, base: PIDGains) -> PIDGains:
    kw = {}
    for (name, (lo, hi)), v in zip(SETPOINT_BOUNDS.items(), x[:len(SETPOINT_BOUNDS)]):
        kw[name] = lo + (hi - lo) * (np.tanh(v) + 1) / 2
    for (grp, names), v in zip(GAIN_GROUPS.items(), x[len(SETPOINT_BOUNDS):]):
        for n in names:
            kw[n] = getattr(base, n) * 2.0 ** (LOG2_GAIN * np.tanh(v))
    return replace(base, **kw)


def _encode(g: PIDGains) -> np.ndarray:
    x = [np.arctanh(np.clip(2 * (getattr(g, n) - lo) / (hi - lo) - 1, -0.999, 0.999))
         for n, (lo, hi) in SETPOINT_BOUNDS.items()]
    return np.array(x + [0.0] * len(GAIN_GROUPS))


def _episode(args):
    gains, doy, seed, weights, year = args
    env = make_env(registry.get("rule_based"), seed, train=False, weights=weights)
    c = PIDController(gains)
    return run_episode(env, c.act, c.reset, doy, seed, year)


def evaluate_gains(gains_list, weights, pool, scenarios=TUNE_SCENARIOS, year=None):
    year = weather_split()[0][-1] if year is None else year
    jobs = [(g, d, s, weights, year) for g in gains_list for d, s in scenarios]
    eps = list(pool.map(_episode, jobs)) if pool else [_episode(j) for j in jobs]
    n = len(scenarios)
    return [summarise(eps[i * n:(i + 1) * n], weights) for i in range(len(gains_list))]


def _fitness(res):
    lost = sum(not e["survived"] for e in res["episodes"])
    return res["score"] - 2.0 * lost                     # hard constraint: any lost crop dominates


def cma_es(f_batch, x0, sigma=0.5, generations=25, seed=0):
    """Minimal CMA-ES (Hansen's purecma, rank-mu + rank-one), maximising f."""
    rng = np.random.default_rng(seed)
    n = len(x0)
    lam = 4 + int(3 * math.log(n))
    mu = lam // 2
    w = np.log(mu + 0.5) - np.log(np.arange(1, mu + 1))
    w /= w.sum()
    mueff = 1 / np.sum(w ** 2)
    cc, cs = (4 + mueff / n) / (n + 4 + 2 * mueff / n), (mueff + 2) / (n + mueff + 5)
    c1 = 2 / ((n + 1.3) ** 2 + mueff)
    cmu = min(1 - c1, 2 * (mueff - 2 + 1 / mueff) / ((n + 2) ** 2 + mueff))
    damps = 1 + 2 * max(0, math.sqrt((mueff - 1) / (n + 1)) - 1) + cs
    chin = math.sqrt(n) * (1 - 1 / (4 * n) + 1 / (21 * n * n))
    m, pc, ps, C = np.array(x0, float), np.zeros(n), np.zeros(n), np.eye(n)
    history, best = [], (-np.inf, m.copy())
    for gen in range(generations):
        D2, B = np.linalg.eigh(C)
        D = np.sqrt(np.maximum(D2, 1e-20))
        z = rng.standard_normal((lam, n))
        y = z @ np.diag(D) @ B.T
        X = m + sigma * y
        fit = np.array(f_batch(X))
        order = np.argsort(-fit)
        if fit[order[0]] > best[0]:
            best = (float(fit[order[0]]), X[order[0]].copy())
        yw = w @ y[order[:mu]]
        m = m + sigma * yw
        invsqrtC = B @ np.diag(1 / D) @ B.T
        ps = (1 - cs) * ps + math.sqrt(cs * (2 - cs) * mueff) * invsqrtC @ yw
        hsig = np.linalg.norm(ps) / math.sqrt(1 - (1 - cs) ** (2 * (gen + 1))) / chin < 1.4 + 2 / (n + 1)
        pc = (1 - cc) * pc + hsig * math.sqrt(cc * (2 - cc) * mueff) * yw
        C = ((1 - c1 - cmu) * C + c1 * (np.outer(pc, pc) + (1 - hsig) * cc * (2 - cc) * C)
             + cmu * (y[order[:mu]].T * w) @ y[order[:mu]])
        sigma *= math.exp((cs / damps) * (np.linalg.norm(ps) / chin - 1))
        history.append({"generation": gen, "best": float(fit[order[0]]), "median": float(np.median(fit)),
                        "sigma": float(sigma)})
        print(f"  CMA-ES gen {gen:2d}: best {fit[order[0]]:.3f}  median {np.median(fit):.3f}  sigma {sigma:.3f}")
    return best, history


def tune(weights, jobs=6, generations=25):
    from .paper import _hot_doy
    OUT.mkdir(parents=True, exist_ok=True)
    print("1. identification (training-year step tests)")
    ident = identify(_hot_doy())
    simc_gains, simc_table = simc(ident)
    with ProcessPoolExecutor(jobs) as pool:
        print("2. SIMC gains, default setpoints")
        default = evaluate_gains([PIDGains()], weights, pool)[0]
        simc_res = evaluate_gains([simc_gains], weights, pool)[0]
        print(f"  untuned PID score {default['score']:.3f}; SIMC score {simc_res['score']:.3f}")
        print("3. CMA-ES refinement")
        f = lambda X: [_fitness(r) for r in evaluate_gains([_decode(x, simc_gains) for x in X], weights, pool)]
        (best_f, best_x), history = cma_es(f, _encode(simc_gains), generations=generations)
    tuned = _decode(best_x, simc_gains)
    record = {"weights": list(map(float, weights)), "tune_scenarios": TUNE_SCENARIOS,
              "tune_year": int(weather_split()[0][-1]), "identification": ident, "simc": simc_table,
              "gains_default": PIDGains().as_dict(), "gains_simc": simc_gains.as_dict(),
              "gains_tuned": tuned.as_dict(), "score_default": default["score"], "score_simc": simc_res["score"],
              "score_tuned": best_f, "objectives_simc": simc_res["objectives"], "cma_history": history}
    (OUT / "tuning.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    write_report(record)
    return record


def load_gains(kind: str) -> PIDGains:
    rec = json.loads((OUT / "tuning.json").read_text(encoding="utf-8"))
    return PIDGains(**rec[f"gains_{kind}"])


def write_report(rec):
    L = ["# PID baseline: identification and tuning", "",
         f"Tuned on {len(rec['tune_scenarios'])} transplant dates of training year {rec['tune_year']} "
         "(the held-out year is never used). All actuators are on/off, so each loop's duty u in [0, 1] is "
         "turned into on/off steps by sigma-delta (time-proportioning) modulation over 15-min steps.", "",
         "## 1. Open-loop identification (step tests in the simulator, stepped minus unstepped run)", "",
         "| Loop | Actuator | Measured | Model | K or k' | tau (h) | theta (h) |", "|---|---|---|---|---|---|---|"]
    for loop, p in rec["identification"].items():
        if "K" in p:
            L.append(f"| {loop} | {p['actuator']} | {p['measured']} | FOPDT | {p['K']:.3g} | {p['tau_h']:.2f} | "
                     f"{p['theta_h']:.2f} |")
        else:
            L.append(f"| {loop} | {p['actuator']} | {p['measured']} | integrating | {p['k_per_h']:.3g} /h | – | "
                     f"{p['theta_h']:.2f} |")
    L += ["", "## 2. SIMC tuning (Skogestad 2003)", "",
          "FOPDT: Kc = tau / (K (tau_c + theta)), Ti = min(tau, 4 (tau_c + theta)). "
          "Integrating: Kc = 1 / (k' (tau_c + theta)), Ti = 4 (tau_c + theta). theta_eff adds half a step for "
          "sampling and half a step for time-proportioning. tau_c = theta_eff for thermal loops, 1 h for pH and "
          "EC, 0.5 h for level, 3 h for the light integral.", "",
          "| Loop | theta_eff (h) | tau_c (h) | Kc | Ti (h) |", "|---|---|---|---|---|"]
    for loop, p in rec["simc"].items():
        L.append(f"| {loop} | {p['theta_eff_h']:.2f} | {p['tau_c_h']:.2f} | {p['Kc']:.3g} | {p['Ti_h']:.2f} |")
    L += ["", "## 3. Refinement (CMA-ES on the w* score, crop loss as a hard constraint)", "",
          f"Training-year w* score: hand-set defaults {rec['score_default']:.3f} -> SIMC {rec['score_simc']:.3f} "
          f"-> CMA-ES {rec['score_tuned']:.3f}.", "",
          "| Parameter | Default | SIMC | Tuned |", "|---|---|---|---|"]
    for k in rec["gains_default"]:
        L.append(f"| {k} | {rec['gains_default'][k]:.3g} | {rec['gains_simc'][k]:.3g} | {rec['gains_tuned'][k]:.3g} |")
    (OUT / "tuning.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("wrote", OUT / "tuning.md")
