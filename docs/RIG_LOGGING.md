# What the rig should log (for sim-to-real validation)

The simulator is calibrated from the literature, checked against plausibility bands and screened for sensitivity; it has not yet been fitted to the Dhulikhel rig. The data below would let a later study:
- calibrate the most sensitive parameters (see `docs/SENSITIVITY.md`);
- validate the simulator's trajectories against the rig;
- test the learned controllers on the real greenhouse.

They are listed most valuable first. Log everything with timestamps in local time, at the control period (15 min) or faster.

## 1. Already measured by the rig (keep, with these details)

| Signal | Note |
|---|---|
| Inside air temperature, RH, CO₂ | Sensor position (height, shading); radiation shield yes/no |
| Solution pH, EC, water temperature, tank level | Record the calibration dates and buffer values of the pH/EC probes |
| LDR reading | Also log, once, the LDR reading at night with the lamp on and off (the lamp calibration the controllers use) |
| Camera indices | Keep the raw images for each capture (re-scoring later), plus the segmentation model version |
| Every actuator command and its actual on-time | Log the command after any safety interlock |

## 2. Cheap additions with high value

| Signal | Why |
|---|---|
| Outdoor temperature and RH (a shielded sensor outside) | Ventilation and pad-cooling decisions; the simulator's weather input |
| Outdoor global radiation (a pyranometer, or a calibrated PV cell) | Transmissivity and energy balance; replaces reanalysis radiation |
| Wind speed (a cup anemometer) | Infiltration and the cover-loss wind terms |
| Energy meter per circuit (heater, lamp, fans and cooler, pumps) | Validates the energy objective; detects derated hardware |
| Water meter on the top-up line and on the pad supply | Water objective; transpiration estimate from the tank balance |
| Volumes of pH-down, pH-up and nutrients used (bottle weights weekly) | Resource objective; tests the charge-balance chemistry |
| Floor/bench surface temperature (one probe) | The simulator's structure-mass node |

## 3. Per crop cycle (manual)

| Item | Why |
|---|---|
| Transplant date and time, number of plants, variety | Episode start; crop parameters |
| Fresh weight of every head at harvest (shoot only), plus 3 heads' dry weight | Yield calibration; dry-matter fraction |
| Tipburn score per head (fraction of leaves affected; photo) | Calibrates the tipburn rate and the Ca-supply reference |
| Bolting / bitterness and a market grade per head | Calibrates the bolting thermal time and the grade mapping |
| Weekly destructive sample (2 heads): fresh and dry weight, leaf area | Growth curve (Van Henten c_eps, LAR) |
| Tap water: EC, pH and alkalinity (a test kit, once per season) | Source-water parameters of the chemistry |
| Nutrient product labels (N, P, K, Ca per ml) | Phosphate per EC·L and concentrate acidity |
| Any fault or intervention (door left open, pump failure, manual dosing, solution change) | Excluded from calibration, or used as disturbance tests |

## 4. Step tests (once per season, ~1 day)

These repeat the simulator's PID identification on the real rig, on a quiet day with no crop or a young crop:
- heater on 2 h, from a stable night;
- both fans on 1 h, at a sunny midday;
- cooler on 1 h, at a sunny midday;
- one nutrient pulse, then one acid pulse, measured over 2 h;
- one top-up pulse.

Record the trajectories at 1-min resolution. These give FOPDT and integrating models that can be compared directly with `results/s1/identify` and used to re-identify the PID baseline.
