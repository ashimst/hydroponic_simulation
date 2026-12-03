"""Gate G0 checks that need full crop cycles (the unit tests are tests/test_env.py).

1. Plausibility: the default rules on the training scenarios (nominal physics)
   must land inside literature bands that were written down *before* running
   (``BANDS``, with sources). A miss means the simulator is recalibrated (within
   the parameter ranges) or the band is justified as inapplicable, before freezing.
2. Sealed-house checks with every actuator off: noon temperature rise over
   outdoors on clear days, and night inversion on clear nights.
3. Actuator value: the default rules with each actuator removed. Every removal
   should cost something sensible; a removal that improves *every* objective
   flags a simulator artefact (for example, an acid dose that is worthless).
Writes g0_report.md next to done.json.
"""
from __future__ import annotations

import numpy as np

from hydroponics_env import EnvConfig
from hydroponics_env.objectives import NAMES
from hydroponics_env.sensors import ACTUATOR_NAMES

from . import registry
from .evaluate import classical, evaluate, run_episode, scenarios
from .envs import make_env

# Literature bands, fixed before running (6 m2 house, 20 % planted, 24 heads, 60 L tank, 35-day cycle).
BANDS = {
    "head_fresh_weight_g": (120.0, 400.0, "butterhead/leaf lettuce at 30-40 DAT in NFT/DWC: 150-350 g "
                                          "(Van Henten 1994; Both 1997; Resh 2013)"),
    "water_L_per_plant_day": (0.05, 0.35, "lettuce crop water use 0.1-0.3 L/plant/day (Resh 2013; Barbosa et al. 2015)"),
    "noon_rise_closed_K": (6.0, 30.0, "unventilated small PE greenhouse on clear days: 8-25 K above outdoors "
                                      "(Kittas et al. 2005; Baille 2001)"),
    "night_min_inside_minus_out_K": (-4.0, 1.0, "clear-night thermal inversion under PE film: inside 1-3 K below "
                                                "outdoors (Papadakis et al. 2000; Teitel et al. 2009)"),
    "night_rh_closed_pct": (75.0, 100.0, "closed greenhouse night RH 85-100 % (Stanghellini & de Jong 1995)"),
    "acid_ml_per_cycle": (10.0, 600.0, "pH-down (~10 % acid) for a 60 L recirculating tank over 5 weeks, "
                                       "tap alkalinity 1-2 meq/L (Resh 2013; grower guides)"),
    "nutrient_ml_per_kg": (8.0, 80.0, "multi-part concentrate per kg of lettuce (mineral uptake ~6 g/kg FW; Resh 2013)"),
    "energy_kWh_per_kg": (2.0, 250.0, "small heated/lit greenhouse, by season (Graamans et al. 2018: 70-180 kWh/kg "
                                      "in cold climates; mild climates far less)"),
}


def _in(v, lo, hi):
    return bool(lo <= v <= hi)


def plausibility(smoke=False):
    cfg = EnvConfig()
    cfg.sim.domain_randomization = False
    arm = registry.get("rules_default")
    res = evaluate(arm, np.array(registry.PLACEHOLDER_W), "train", smoke=smoke, config=cfg,
                   controller_fn=lambda env: classical("rules", env))
    eps = res["episodes"]
    n_plants = cfg.crop.n_plants
    m = {
        "head_fresh_weight_g": float(np.mean([e["fresh_weight_g"] for e in eps])),
        "water_L_per_plant_day": float(np.mean([e["transpiration_L"] / n_plants / max(e["days"], 1e-9) for e in eps])),
        "acid_ml_per_cycle": float(np.mean([e["acid_ml"] for e in eps])),
        "nutrient_ml_per_kg": float(np.mean([e["nutrient_ml"] / max(e["fresh_weight_g"] * n_plants / 1000, 1e-9)
                                             for e in eps])),
        "energy_kWh_per_kg": float(np.mean([e["energy_kwh"] / max(e["fresh_weight_g"] / 1000, 1e-9) for e in eps])),
    }
    by_season = {}
    for e in eps:
        s = ("winter" if e["start_doy"] < 60 or e["start_doy"] >= 335 else "spring" if e["start_doy"] < 152
             else "monsoon" if e["start_doy"] < 274 else "autumn")
        by_season.setdefault(s, []).append(e)
    seasons = {s: {"fresh_weight_g": float(np.mean([e["fresh_weight_g"] for e in v])),
                   "quality": float(np.mean([e["quality"] for e in v])),
                   "tipburn": float(np.mean([e["tipburn"] for e in v])),
                   "bolting": float(np.mean([e["bolting"] for e in v])),
                   "energy_kwh_per_plant": float(np.mean([e["energy_kwh"] for e in v])),
                   "n": len(v)} for s, v in by_season.items()}
    return m, seasons, res


def sealed_house(smoke=False):
    """Every actuator off for a few days in a clear spring week and a clear winter week."""
    cfg = EnvConfig()
    cfg.sim.domain_randomization = False
    cfg.sim.cycle_days = 0.5 if smoke else 7.0
    rises, inversions, night_rh = [], [], []
    for year, doy in ((2019, 330), (2020, 75), (2021, 100)):
        env = make_env(registry.get("do_nothing"), 1, split="val", config=cfg, shield=False)
        env.unwrapped.years = (year,)
        env.reset(seed=1, options={"year": year, "start_doy": doy})
        while True:
            _, _, te, tr, i = env.step(np.zeros(len(ACTUATOR_NAMES), dtype=np.int8))
            if 11.0 <= i["hour"] < 14.0 and i["outdoor_solar"] > 650:
                rises.append(i["temperature"] - i["outdoor_temp"])
            if (i["hour"] < 5.0 or i["hour"] >= 22.0) and i["cloud"] < 0.2 and i["day"] > 1:
                inversions.append(i["temperature"] - i["outdoor_temp"])
            if i["hour"] < 5.0 and i["day"] > 1:
                night_rh.append(i["humidity"])
            if te or tr:
                break
    return {"noon_rise_closed_K": float(np.mean(rises)) if rises else float("nan"),
            "night_min_inside_minus_out_K": float(np.min(inversions)) if inversions else float("nan"),
            "night_rh_closed_pct": float(np.mean(night_rh)) if night_rh else float("nan")}


def actuator_value(smoke=False):
    """Default rules with each actuator removed, on the tune scenarios (nominal physics)."""
    cfg = EnvConfig()
    cfg.sim.domain_randomization = False
    w = np.array(registry.PLACEHOLDER_W)
    arm = registry.get("rules_default")
    scen = scenarios("smoke" if smoke else "tune")

    def run(mask):
        hook = (lambda env: env.unwrapped.set_availability(mask)) if mask is not None else None
        return evaluate(arm, w, "val", smoke=smoke, config=cfg, env_hook=hook, scenario_list=list(scen),
                        controller_fn=lambda env: classical("rules", env))
    full = run(None)
    out = {"full": {"objectives": full["objectives"], "score": full["score"], "feasible": full["feasible"]}}
    for i, a in enumerate(ACTUATOR_NAMES):
        m = np.ones(len(ACTUATOR_NAMES), dtype=np.int8)
        m[i] = 0
        r = run(m)
        d = {k: r["objectives"][k] - full["objectives"][k] for k in NAMES}
        better = [d["yield_g"] >= 0, d["quality"] >= 0, d["energy_kwh"] <= 0, d["resource_units"] <= 0]
        out[a] = {"objectives": r["objectives"], "delta": d, "score": r["score"], "feasible": r["feasible"],
                  "crop_loss_rate": r["crop_loss_rate"],
                  "artefact_flag": bool(all(better) and any([d["yield_g"] > 0, d["quality"] > 0,
                                                             d["energy_kwh"] < 0, d["resource_units"] < 0]))}
    return out


def run_checks(out, smoke=False, jobs=1) -> dict:
    m, seasons, _ = plausibility(smoke)
    m.update(sealed_house(smoke))
    bands = {k: {"value": m[k], "lo": lo, "hi": hi, "ok": _in(m[k], lo, hi), "source": src}
             for k, (lo, hi, src) in BANDS.items() if k in m}
    av = actuator_value(smoke)
    L = ["# Gate G0: plausibility and actuator value", "",
         "## Plausibility (default rules, training years, nominal physics; bands fixed before running)", "",
         "| Quantity | Value | Band | OK | Source |", "|---|---|---|---|---|"]
    for k, b in bands.items():
        L.append(f"| {k} | {b['value']:.3g} | {b['lo']:g}-{b['hi']:g} | {'yes' if b['ok'] else '**NO**'} | {b['source']} |")
    L += ["", "### By season", "", "| Season | n | Head (g) | Quality | Tipburn | Bolting | kWh/plant |",
          "|---|---|---|---|---|---|---|"]
    for s, v in seasons.items():
        L.append(f"| {s} | {v['n']} | {v['fresh_weight_g']:.0f} | {v['quality']:.3f} | {v['tipburn']:.3f} | "
                 f"{v['bolting']:.3f} | {v['energy_kwh_per_plant']:.2f} |")
    L += ["", "## Actuator value (default rules with one actuator removed; change vs all actuators)", "",
          "| Removed | d yield (g) | d quality | d energy (kWh) | d resources | crop loss | artefact? |",
          "|---|---|---|---|---|---|---|"]
    for a in ACTUATOR_NAMES:
        d = av[a]["delta"]
        L.append(f"| {a} | {d['yield_g']:+.1f} | {d['quality']:+.3f} | {d['energy_kwh']:+.2f} | "
                 f"{d['resource_units']:+.2f} | {av[a]['crop_loss_rate']:.2f} | "
                 f"{'**FLAG**' if av[a]['artefact_flag'] else 'no'} |")
    (out / "g0_report.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    return {"plausibility": bands, "seasons": seasons, "actuator_value": av,
            "all_bands_ok": all(b["ok"] for b in bands.values()),
            "artefacts": [a for a in ACTUATOR_NAMES if av[a]["artefact_flag"]]}
