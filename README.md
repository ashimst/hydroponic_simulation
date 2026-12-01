# Hydroponic lettuce greenhouse: simulator and multi-objective RL study

This is a simulator of the Dhulikhel sunlit lettuce greenhouse rig, plus a two-stage reinforcement-learning study. The study first chooses a reward from a Pareto front. It then benchmarks every method against that reward.

## Layout

```
hydroponics_env/     the simulator (Gymnasium env)
  config.py          every physical and economic parameter, with units
  weather.py         Dhulikhel weather (Open-Meteo ERA5 CSV; synthetic fallback)
  climate.py         air temperature, humidity/VPD, CO2, light
  crop.py            lettuce growth (Van Henten 1994 + light saturation), transpiration, stress, health
  reservoir.py       volume, EC (nutrient mass balance), pH (buffer + nitrate alkalinisation), water temperature
  dynamics.py        coupled state + RK4 integrator
  vision.py          top-down camera: pixel area, greenness, health index
  quality.py         harvest quality: visual x (1 - tipburn) x (1 - bolting), market grade
  objectives.py      the 4 objectives and how a preference turns them into a reward
  sensors.py, env.py observation vector; HydroponicsEnv
controllers.py       DoNothing, RuleBased(setpoints), Privileged
experiments/         the study (see experiments/README.md)
scripts/fetch_weather.py
tests/
```

## The rig, as modelled

- **Sensors:**
  - Air: CO2, humidity, temperature, LDR light.
  - Reservoir: pH, EC, water temperature, volume.
  - Camera: canopy pixel area, greenness index, health index, tipburn index (browned leaf-margin fraction). It updates hourly, and only when there is enough light.
  - Quality cues the controller logs from its own sensors: the 24 h daily light integral (from the LDR) and the heat dose behind bolting (degree-hours above 24 °C, from the air-temperature sensor).
- **Actuators** (on/off, `MultiBinary(9)`):
  - pH up and pH down: one dose pulse per step.
  - EC up: fires all 3 nutrient pumps, one pulse each.
  - Inlet fan and exhaust fan.
  - Grow light and heater.
  - Water top-up.
  - Evaporative cooler: a wet pad with its own blower (900 m³/h, 150 W). It cools outside air toward its wet-bulb temperature, so it works well in dry heat and little in humid air. It adds humidity and uses mains water.
- **Step and episode:** each step is 15 minutes. An episode is one 35-day crop cycle, from transplant to harvest, starting on a random date in the weather record.

## Objectives (per crop cycle, per plant, no currency)

| Objective | Unit | Sense |
|---|---|---|
| Marketable yield | g per plant (fresh weight × market grade) | maximise |
| Quality Q | 0–1: camera health and greenness, minus tipburn and bolting | maximise (**highest priority**) |
| Energy | kWh per plant | minimise |
| Resources | resource units per plant (nutrient, pH chemicals, water) | minimise |

**Crop loss is a hard constraint:** a lost crop is worth 0, and any policy that loses a crop is infeasible. Training enforces it too, with a fixed reward penalty on the step the crop dies (`objectives.CROP_LOSS_PENALTY`). Without it, a cost-heavy weighting learns to let the crop die to save energy and resources.

**No money anywhere.** Electricity is counted as energy. The consumables are combined into *resource units*: one unit is what 1 ml of nutrient concentrate costs. pH chemicals and water are converted with global-average *relative* unit costs (`config.ResourceConfig`; water is 0.1 unit per litre). Only these ratios enter, so no currency or national price level appears.

**Portable scale.** The reward is `w · objectives / SCALE`, where `SCALE` is the default rule controller's own per-cycle result on the same rig and weather. Every objective is therefore measured relative to that baseline (1.0 = one rules cycle), and a weight vector means the same trade-off anywhere. To move the model to another site or greenhouse:
1. Load that site's weather and rig parameters.
2. Run `python -m experiments calibrate`.
3. Paste the printed `SCALE`.

Every step, the env reports `info["objectives"]` (per-step increments that sum to the cycle totals). Quality thresholds are in `config.QualityConfig`.

## Quick start

```bash
pip install -r requirements.txt
python scripts/fetch_weather.py      # REQUIRED before real runs (otherwise synthetic weather)
python -m pytest tests -q
python -m experiments smoke          # whole pipeline with a tiny budget (~1 min)
python -m experiments list           # arms and estimated hours
```

## Calibration notes

These come from the default rule controller (cooler on above 29 °C when RH < 80 %) on 24 scenarios in the held-out year of the real Dhulikhel weather.
- **Rules:** 285 g marketable per plant, Q 0.84, 11.0 kWh and 52 resource units per plant per cycle. Every scenario survives.
- **Do-nothing:** infeasible (16 g, Q 0.15).
- **Season:** quality is 0.92–0.99 from October to February. In the hot months it is 0.69–0.86 under the rules, limited mainly by heat bolting. The cooler is the lever: before it was added, summer quality was 0.62–0.75 and the yearly average was 0.77.
- **Lamp trade-off:** running the lamp all night raises fresh weight but causes tipburn, so it lowers quality.
- **Still estimates, to check on the real rig:** the bolting model (24 °C base, 4000 degree-hours scale), the tipburn thresholds, and the relative unit costs. All are in `config.py`.
