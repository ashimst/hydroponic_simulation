# Hydroponic lettuce greenhouse: simulator and a residual, graph-structured RL study

This repository holds a simulator of the Dhulikhel sunlit lettuce greenhouse rig and a pre-registered study of learned control on it.

- **Study design** (claims, protocol, stages): [`RESEARCH_DESIGN.md`](RESEARCH_DESIGN.md).
- **Simulator model and every parameter** (unit, source, range): [`docs/SIMULATOR.md`](docs/SIMULATOR.md).

## Layout

```
hydroponics_env/        the simulator (Gymnasium env)
  config.py             every parameter with unit, source, range, DR flag; geometric_scale, replicate
  site.py               elevation -> pressure, air density, psychrometrics, CO2 conversion
  weather.py            ERA5 hourly weather (temperature, RH, radiation, wind, cloud)
  climate.py            air exchange, evaporative pad, sky, Penman-Monteith transpiration
  reservoir.py          charge-balance pH (phosphate + carbonate), dosing pulses
  crop.py               Van Henten growth, root-zone response, Fe chlorosis, health
  quality.py            Ca-transport tipburn, thermal-time bolting, necrosis, grade
  dynamics.py           state, coupled derivatives (exact flux accumulators), RK4
  sensors.py, vision.py observation layout, noisy sensors, camera with CV error
  objectives.py         4 objectives per plant (no currency), SCALE, reward
  env.py                HydroponicsEnv: splits, DR, hooks, snapshot, versioning
  docs.py               generates docs/SIMULATOR.md
controllers.py          rules (lamp-compensated, outdoor-aware), privileged rules, PID (SIMC + CMA-ES)
experiments/            the study: tasks, batches, registry, learners, graph policies, graph sources, stress, RARL, statistics
frozen/                 frozen inputs (SCALE, w*, tuned baselines, hyper-parameters, mechanism graph)
outsourcing/            Kaggle notebook and scripts to run parts elsewhere and merge them back
docs/                   SIMULATOR.md, SENSITIVITY.md, RIG_LOGGING.md
archive/                exploratory runs and drafts, by date (pilot evidence only)
tests/                  simulator acceptance tests (G0) and experiment-layer tests
```

## Quick start

```bash
pip install -r requirements.txt
python scripts/fetch_weather.py                  # ERA5 weather for Dhulikhel (cached CSV)
python -m pytest tests                           # acceptance tests
python -m experiments smoke                      # every task verb with a tiny budget
python -m experiments status                     # progress of every batch
```

```python
from hydroponics_env import HydroponicsEnv
env = HydroponicsEnv(split="train", seed=0)
obs, info = env.reset()
obs, reward, terminated, truncated, info = env.step(env.action_space.sample())
```

## The rig, as modelled

| Aspect | Details |
|---|---|
| Rig | 6 m² polyethylene house at 1,550 m: 24 lettuce heads on 1.2 m², 60 L recirculating tank |
| Actuators | 9 on/off actuators, unchanged from the rig: pH up, pH down, nutrients (3 pumps), inlet fan, exhaust fan, LED lamp, heater, water top-up, evaporative pad cooler. 15-min control steps; 35-day episodes |
| Sensors | Air CO₂, RH and temperature; LDR; tank pH, EC, water temperature and level; outdoor T/RH; camera (canopy cover, greenness, health, tipburn) with CV noise and bias |
| Quality cues | Two cues the rig computes from its own readings: 24 h light integral and heat dose |
| Objectives (per plant) | Marketable yield (g), quality (0–1, top priority), electricity (kWh), consumables (resource units; no currency). Crop loss is a hard constraint |
