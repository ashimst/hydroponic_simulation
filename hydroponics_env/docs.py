"""Generate docs/SIMULATOR.md from the code: ``python -m hydroponics_env.docs``.

The parameter table is built from the declarations in config.py (value, unit,
source, range, domain randomisation), so the documentation cannot drift from
the simulator.
"""
from __future__ import annotations

from pathlib import Path

from .config import EnvConfig, parameters
from .env import ENV_VERSION, SPLITS, config_hash
from .sensors import ACTUATOR_NAMES, OBS_LAYOUT_VERSION, OBS_NAMES
from .site import SitePhysics

OUT = Path(__file__).resolve().parents[1] / "docs" / "SIMULATOR.md"

MODEL = """
## Model summary

One episode is one lettuce crop cycle (transplant at 06:00 -> harvest after 35 days) in a
small sunlit polyethylene greenhouse with a recirculating nutrient tank. The controller
switches 9 on/off actuators every 15 minutes; the physics is integrated with RK4 sub-steps
(shortened automatically when air exchange is fast).

**State** (`dynamics.py`): air temperature; a lumped floor/bench/structure mass; tank water
enthalpy; absolute humidity; CO2; Van Henten crop dry weights (non-structural, structural);
tank volume, nutrients (EC x L), total phosphate and net alkalinity; crop health and
greenness. Seven accumulator states integrate every external flux of heat, water, CO2,
nutrients and phosphate, so closure is exact bookkeeping (tests/test_env.py).

**Site** (`site.py`): pressure from the barometric formula at the site elevation (84 kPa at
Dhulikhel); air density, the psychrometric constant, CO2 kg/m3 per ppm and the
pressure-aware wet-bulb temperature follow from it.

**Energy** (`dynamics.py`, `climate.py`): one radiation budget. Transmitted sun and the
lamp's photon output fall on the crop area and the floor; the canopy's absorbed share is
split by Penman-Monteith (Stanghellini 1987 form; stomatal resistance from light, CO2 and
VPD after Vanthoor 2011; boundary-layer resistance from canopy air speed, which the fans and
the cooler raise) into transpiration and sensible heat for the air; the rest heats the
structure mass (a small fraction heats the air directly). The lamp's non-photon power,
the heater, fans and cooler blower all end as heat in the air. Losses: film conduction with
a wind term, infiltration with a wind term, ventilation, the evaporative pad supply, ground
conduction from the floor, and long-wave loss to a cloud-dependent sky (Swinbank 1963),
which allows clear-night inversions. Condensation on the film releases latent heat.

**Root zone** (`reservoir.py`): pH is solved every sub-step from a charge balance over the
tank's amounts: phosphate buffer (pKa 2.15 / 7.2 / 12.35), an open carbonate system in
equilibrium with the greenhouse CO2 at site pressure (times a root-respiration factor), and
net strong base (alkalinity). Nitrate uptake and alkaline top-up water raise the pH;
pH-down, the acidic nutrient concentrate and (in reverse) pH-up act on the alkalinity.
Unmanaged solutions drift to pH 7-7.5, as in practice.

**Crop** (`crop.py`): Van Henten (1994) growth with canopy light saturation; growth is
scaled by root-zone factors (pH optimum 5.5-6.2, EC, water temperature, tank level) and
health. Greenness tracks health, nitrogen supply and iron availability, which falls above
pH ~6.6 (chlorosis over days). Health declines under damaging stress (pH far off, salinity,
starvation, hot/cold water, dry roots, heat, cold, severe VPD, disease-prone humidity).
The marketable head is the shoot (roots are not sold).

**Quality** (`quality.py`): Q = visual x (1 - tipburn) x (1 - bolting). Tipburn hazard =
growth activity x (1 - Ca supply); Ca supply is the larger of leaf transpiration relative to
demand and night root-pressure supply (humid nights help), both reduced by salinity. Bolting
is thermal time above 24 C past an onset dose. Severe stress leaves permanent necrosis.

**Sensors** (`sensors.py`, `vision.py`): noisy inside sensors, an outdoor T/RH sensor, a
camera whose CV estimates carry per-capture noise and a per-cycle bias (tipburn below the
detection limit reads zero), and two quality cues the rig computes from its own noisy
readings (24 h light integral, heat dose). The light sensor sees sun + lamp; controllers
subtract their own lamp with a known calibration.

**Objectives** (`objectives.py`): per plant, marketable g, quality, kWh and resource units
(consumables combined by relative cost; no currency), normalised by the default rules'
result on the training years (SCALE); reward = w . (objectives / SCALE); crop loss costs a
fixed penalty and is a hard constraint in evaluation.

**Data**: ERA5 hourly weather (Open-Meteo) for the site; years split chronologically
(train {train}, validation {val}, test {test}, hot-year test {hot}); every episode window
lies inside its split.
"""


def _fmt(v):
    if isinstance(v, float):
        return f"{v:.4g}"
    return str(v)


def generate() -> str:
    cfg = EnvConfig()
    sp = SitePhysics(cfg.site)
    L = ["# Simulator: model and parameters", "",
         f"Generated by `python -m hydroponics_env.docs` from the code. Simulator version {ENV_VERSION}, "
         f"observation layout {OBS_LAYOUT_VERSION}, configuration hash `{config_hash(cfg)}`.",
         MODEL.format(**{k: ", ".join(map(str, v)) for k, v in SPLITS.items()}),
         f"Site pressure {sp.P_kPa:.2f} kPa; psychrometric constant {sp.gamma_kPa_K:.4f} kPa/K; "
         f"1 ppm CO2 = {sp.ppm_to_kg_m3:.3e} kg/m3 at 20 C.", "",
         f"**Actions (9):** {', '.join(ACTUATOR_NAMES)}.", "",
         f"**Observation ({len(OBS_NAMES)}):** {', '.join(OBS_NAMES)}.", "",
         "## Parameters", "",
         "DR = sampled by domain randomisation, uniformly over nominal +- scale x (distance to the range edge); "
         "log-uniform when the range spans more than a factor of 2. Training uses scale 0.5, DR-wide 1.0.", ""]
    section = None
    for sec, name, value, meta in parameters(cfg):
        if sec != section:
            L += ["", f"### {sec}", "", "| Parameter | Value | Unit | Range | DR | Source |", "|---|---|---|---|---|---|"]
            section = sec
        if isinstance(value, dict):
            value = "; ".join(f"{k} {_fmt(v)}" for k, v in value.items())
        rng = f"{_fmt(meta.get('lo'))} - {_fmt(meta.get('hi'))}" if meta.get("lo") is not None else ""
        L.append(f"| {name} | {_fmt(value)} | {meta.get('unit', '')} | {rng} | {'yes' if meta.get('dr') else ''} | "
                 f"{meta.get('source', '')} |")
    return "\n".join(L) + "\n"


def main():
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(generate(), encoding="utf-8")
    print("wrote", OUT)


if __name__ == "__main__":
    main()
