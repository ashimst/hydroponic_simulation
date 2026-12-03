"""PID baseline, step 1-2: identify each loop on the training years, tune it with SIMC.

Step 3 (CMA-ES refinement at a preference w) is ``tuning.tune(PIDSpace(simc), ...)``,
run once per front preference (the PID front that selects w*).

1. **Identification (open-loop step tests in the simulator, nominal physics, the
   last training year).** The run with the actuator stepped on is compared with
   the same run with it off (same seed and weather), so weather drift cancels.
   * Thermal loops (heater, vents, evaporative cooler): first order plus dead
     time (FOPDT): K, tau, theta.
   * Chemical, water and light loops are integrating: slope k' per hour at full duty.
2. **SIMC (Skogestad 2003)** with closed-loop time constant tau_c:
   * FOPDT:       Kc = tau / (K (tau_c + theta)),  Ti = min(tau, 4 (tau_c + theta))
   * integrating: Kc = 1 / (k' (tau_c + theta)),   Ti = 4 (tau_c + theta)
   * theta includes half a control step (sampling) and half a step of
     time-proportioning delay; tau_c = theta for thermal loops ("tight but
     robust"), 1 h for pH and EC, 0.5 h for the level, 3 h for the light integral.
"""
from __future__ import annotations

import math
from dataclasses import replace

import numpy as np

from controllers import PIDGains
from hydroponics_env import EnvConfig
from hydroponics_env.env import SPLITS
from hydroponics_env.sensors import ACTUATOR_NAMES

from . import registry
from .envs import make_env

DT_H = 0.25
IDENT_YEAR = SPLITS["train"][-1]
TAU_C = {"ec": 1.0, "ph": 1.0, "level": 0.5, "dli": 3.0}


def _run(doy, hour, actuator, on, hours, key, warm_h=2.0, seed=3000):
    cfg = EnvConfig()
    cfg.sim.domain_randomization = False
    env = make_env(registry.get("rules_default"), seed, split="val", config=cfg, shield=False)
    env.unwrapped.years = (IDENT_YEAR,)
    env.reset(seed=seed, options={"start_doy": doy, "year": IDENT_YEAR})
    u = env.unwrapped
    base = np.zeros(len(ACTUATOR_NAMES), dtype=np.int8)
    k = [ACTUATOR_NAMES.index(a) for a in actuator.split("+")]
    t = 6.0
    while t < hour - warm_h:
        env.step(base)
        t += DT_H
    for _ in range(int(warm_h / DT_H)):
        env.step(base)
    traj = []
    for _ in range(int(hours / DT_H)):
        a = base.copy()
        a[k] = 1 if on else 0
        _, _, _, _, info = env.step(a)
        traj.append(u.rig_log.dli_mol if key == "dli" else info[key])
    return np.array(traj)


def _response(doy, hour, actuator, key, hours):
    y = _run(doy, hour, actuator, True, hours, key) - _run(doy, hour, actuator, False, hours, key)
    return np.arange(1, len(y) + 1) * DT_H, y


def fit_fopdt(t, y):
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
    theta = float(t[np.argmax(np.abs(y) > 0.1 * np.abs(y[-1]))] - DT_H) if np.any(y) else 0.0
    m = t > theta
    k = float(np.polyfit(t[m], y[m], 1)[0])
    return {"k_per_h": k, "theta_h": max(theta, 0.0)}


def hot_doy(year=IDENT_YEAR) -> int:
    """The training-year day with the hottest mean noon temperature (vent / cooler step tests)."""
    from hydroponics_env.weather import load_weather
    rec = load_weather()
    m = (rec.year == year) & (rec.hour == 12) & (rec.doy < 330)
    i = int(np.argmax(rec.temp_c[m]))
    return int(rec.doy[m][i])


def identify(smoke=False):
    hd = hot_doy()
    tests = {
        "heat": ("heater", 15, 22.0, "temperature", 6.0, "fopdt"),
        "vent": ("inlet_fan+exhaust_fan", hd, 11.0, "temperature", 4.0, "fopdt"),
        "evap": ("cooler", hd, 11.0, "temperature", 4.0, "fopdt"),
        "ec": ("ec_up", 60, 9.0, "EC", 2.0, "int"),
        "ph": ("ph_down", 60, 9.0, "pH", 1.0, "int"),
        "level": ("water_up", 60, 9.0, "volume_L", 1.0, "int"),
        "dli": ("light", 15, 22.0, "dli", 4.0, "int"),
    }
    ident = {}
    for loop, (act, doy, hour, key, hours, kind) in tests.items():
        t, y = _response(doy, hour, act, key, 1.0 if smoke else hours)
        ident[loop] = {"actuator": act, "measured": key, "start_doy": doy, "hour": hour,
                       **(fit_fopdt(t, y) if kind == "fopdt" else fit_integrating(t, y))}
    return ident


def simc(ident, capacity_L=60.0):
    out = {}
    for loop, p in ident.items():
        theta = p["theta_h"] + DT_H / 2 + DT_H / 2
        tc = TAU_C.get(loop, theta)
        if "K" in p:
            K = max(abs(p["K"]), 1e-6)
            kc, ti = p["tau_h"] / (K * (tc + theta)), min(p["tau_h"], 4 * (tc + theta))
        else:
            k = max(abs(p["k_per_h"]) / (capacity_L if loop == "level" else 1.0), 1e-6)
            kc, ti = 1.0 / (k * (tc + theta)), 4 * (tc + theta)
        out[loop] = {"theta_eff_h": theta, "tau_c_h": tc, "Kc": kc, "Ti_h": ti}
    g = dict(heat_kp=out["heat"]["Kc"], heat_ti=out["heat"]["Ti_h"],
             vent_kp=out["vent"]["Kc"], vent_ti=out["vent"]["Ti_h"],
             evap_kp=out["evap"]["Kc"], evap_ti=out["evap"]["Ti_h"],
             ec_kp=out["ec"]["Kc"], ec_ti=out["ec"]["Ti_h"],
             ph_kp=out["ph"]["Kc"], ph_ti=out["ph"]["Ti_h"],
             level_kp=out["level"]["Kc"], dli_kp=out["dli"]["Kc"], dli_ti=out["dli"]["Ti_h"])
    return replace(PIDGains(), **g), out


def report(ident, simc_table, gains) -> str:
    L = ["# PID baseline: identification and SIMC tuning", "",
         f"Step tests on training year {IDENT_YEAR}, nominal physics (stepped minus unstepped run). All actuators "
         "are on/off: each loop's duty u in [0, 1] becomes on/off steps by sigma-delta (time-proportioning) "
         "modulation over 15-min steps.", "",
         "| Loop | Actuator | Measured | Model | K or k' | tau (h) | theta (h) |", "|---|---|---|---|---|---|---|"]
    for loop, p in ident.items():
        if "K" in p:
            L.append(f"| {loop} | {p['actuator']} | {p['measured']} | FOPDT | {p['K']:.3g} | {p['tau_h']:.2f} | "
                     f"{p['theta_h']:.2f} |")
        else:
            L.append(f"| {loop} | {p['actuator']} | {p['measured']} | integrating | {p['k_per_h']:.3g} /h | - | "
                     f"{p['theta_h']:.2f} |")
    L += ["", "| Loop | theta_eff (h) | tau_c (h) | Kc | Ti (h) |", "|---|---|---|---|---|"]
    for loop, p in simc_table.items():
        L.append(f"| {loop} | {p['theta_eff_h']:.2f} | {p['tau_c_h']:.2f} | {p['Kc']:.3g} | {p['Ti_h']:.2f} |")
    return "\n".join(L) + "\n"
