"""Sensor readings, the observation vector, and its inverse for controllers."""
from __future__ import annotations

import math

import numpy as np

# name -> (centre, half-range): normalised = (value - centre) / half_range
SENSOR_SCALES = {
    "co2": (800.0, 800.0),          # ppm
    "humidity": (50.0, 50.0),       # %RH
    "temperature": (20.0, 20.0),    # C
    "pH": (6.0, 2.0),
    "EC": (1.5, 1.5),               # mS/cm
    "water_temp": (20.0, 15.0),     # C
    "ldr": (250.0, 250.0),          # canopy PAR, W/m2
    "volume": None,                 # scaled by reservoir capacity
    "pixel_area": (0.5, 0.5),
    "greenness": (0.5, 0.5),
    "health_index": (0.5, 0.5),
    "tipburn_index": (0.1, 0.1),    # camera: browned leaf-margin fraction (0..0.2 spans the range)
}
SENSOR_NAMES = list(SENSOR_SCALES)
ACTUATOR_NAMES = ["ph_up", "ph_down", "ec_up", "inlet_fan", "exhaust_fan", "light", "heater", "water_up", "cooler"]
N_ACT = len(ACTUATOR_NAMES)
# Quality cues the controller logs from its own sensors: the 24 h daily light integral
# (from the LDR) and the heat dose behind bolting (degree-hours above the base, from
# the air-temperature sensor), as the bolting fraction it implies.
QUALITY_CUE_NAMES = ["dli_24h", "heat_dose"]
EXTRA_NAMES = (["hour_sin", "hour_cos", "crop_progress"] + [f"prev_{a}" for a in ACTUATOR_NAMES]
               + ["camera_staleness"] + QUALITY_CUE_NAMES)
OBS_NAMES = SENSOR_NAMES + EXTRA_NAMES
OBS_DIM = len(OBS_NAMES)
STALENESS_CAP_H = 12.0


def read_sensors(truth: dict, camera_readings: dict, sensor_cfg, rng) -> dict:
    """Noisy physical readings from the true values (camera values are already noisy)."""
    sd = sensor_cfg.noise_std
    r = {
        "co2": truth["co2"] + rng.normal(0, sd["co2"]),
        "humidity": min(max(truth["humidity"] + rng.normal(0, sd["humidity"]), 0.0), 100.0),
        "temperature": truth["temperature"] + rng.normal(0, sd["temperature"]),
        "pH": truth["pH"] + rng.normal(0, sd["pH"]),
        "EC": max(truth["EC"] + rng.normal(0, sd["EC"]), 0.0),
        "water_temp": truth["water_temp"] + rng.normal(0, sd["water_temp"]),
        "ldr": max(truth["ldr"] * (1.0 + rng.normal(0, sd["ldr_rel"])), 0.0),
        "volume": max(truth["volume"] + rng.normal(0, sd["volume"]), 0.0),
    }
    r.update(camera_readings)
    return r


def build_observation(readings: dict, capacity_L: float, hour: float, progress: float,
                      prev_action, staleness_h: float, dli_mol: float = 0.0,
                      heat_dose: float = 0.0) -> np.ndarray:
    vals = []
    for name in SENSOR_NAMES:
        if name == "volume":
            vals.append(2.0 * readings[name] / capacity_L - 1.0)
        else:
            centre, half = SENSOR_SCALES[name]
            vals.append((readings[name] - centre) / half)
    angle = 2.0 * math.pi * hour / 24.0
    vals += [math.sin(angle), math.cos(angle), 2.0 * progress - 1.0]
    vals += [2.0 * float(a) - 1.0 for a in prev_action]
    vals.append(2.0 * min(staleness_h, STALENESS_CAP_H) / STALENESS_CAP_H - 1.0)
    vals += [(dli_mol - 25.0) / 25.0, 2.0 * heat_dose - 1.0]
    return np.clip(np.array(vals, dtype=np.float32), -1.0, 1.0)


def decode_observation(obs, capacity_L: float = 60.0) -> dict:
    """Inverse of ``build_observation`` (within clipping), for rule-based controllers."""
    out = {}
    for i, name in enumerate(SENSOR_NAMES):
        if name == "volume":
            out[name] = (float(obs[i]) + 1.0) / 2.0 * capacity_L
        else:
            centre, half = SENSOR_SCALES[name]
            out[name] = float(obs[i]) * half + centre
    n = len(SENSOR_NAMES)
    out["hour"] = (math.degrees(math.atan2(obs[n], obs[n + 1])) / 15.0) % 24.0
    out["crop_progress"] = (float(obs[n + 2]) + 1.0) / 2.0
    if len(obs) >= len(OBS_NAMES):                       # quality cues logged by the rig itself
        out["dli_24h"] = float(obs[OBS_NAMES.index("dli_24h")]) * 25.0 + 25.0
        out["heat_dose"] = (float(obs[OBS_NAMES.index("heat_dose")]) + 1.0) / 2.0
    return out
