"""Sensor readings, the observation vector, and its inverse for controllers.

Observation layout (``OBS_NAMES``, all entries scaled to [-1, 1]):

  inside sensors (8)   co2, humidity, temperature, pH, EC, water_temp, ldr, volume
  outdoor sensors (2)  outdoor_temperature, outdoor_humidity
  camera (4)           pixel_area, greenness, health_index, tipburn_index
  time (3)             hour_sin, hour_cos, crop_progress
  previous action (9)  prev_<actuator>
  camera_staleness (1)
  quality cues (2)     dli_24h, heat_dose   -- logged by the rig from its OWN noisy readings
  availability (9)     avail_<actuator>     -- 1 if the actuator is installed and working

The residual wrapper appends the rule controller's proposed action (9 more).
The LDR sees sun + lamp; controllers subtract the lamp with a known calibration
(``lamp_compensated_par``).
"""
from __future__ import annotations

import math

import numpy as np

OBS_LAYOUT_VERSION = "1.0"

# name -> (centre, half-range): normalised = (value - centre) / half_range
SENSOR_SCALES = {
    "co2": (800.0, 800.0),            # ppm, 0-1600
    "humidity": (50.0, 50.0),         # %RH
    "temperature": (15.0, 30.0),      # C, -15..45
    "pH": (6.0, 2.0),                 # 4..8
    "EC": (1.5, 1.5),                 # mS/cm, 0..3
    "water_temp": (20.0, 20.0),       # C, 0..40
    "ldr": (300.0, 300.0),            # canopy PAR, W/m2, 0..600
    "volume": None,                   # scaled by reservoir capacity
}
OUTDOOR_SCALES = {
    "outdoor_temperature": (15.0, 30.0),
    "outdoor_humidity": (50.0, 50.0),
}
CAMERA_SCALES = {
    "pixel_area": (0.5, 0.5),
    "greenness": (0.5, 0.5),
    "health_index": (0.5, 0.5),
    "tipburn_index": (0.1, 0.1),      # browned leaf-margin fraction, 0..0.2
}
ALL_SCALES = {**SENSOR_SCALES, **OUTDOOR_SCALES, **CAMERA_SCALES}
SENSOR_NAMES = list(SENSOR_SCALES)
OUTDOOR_NAMES = list(OUTDOOR_SCALES)
CAMERA_NAMES = list(CAMERA_SCALES)
READING_NAMES = SENSOR_NAMES + OUTDOOR_NAMES + CAMERA_NAMES

ACTUATOR_NAMES = ["ph_up", "ph_down", "ec_up", "inlet_fan", "exhaust_fan", "light", "heater", "water_up", "cooler"]
N_ACT = len(ACTUATOR_NAMES)
QUALITY_CUE_NAMES = ["dli_24h", "heat_dose"]
EXTRA_NAMES = (["hour_sin", "hour_cos", "crop_progress"] + [f"prev_{a}" for a in ACTUATOR_NAMES]
               + ["camera_staleness"] + QUALITY_CUE_NAMES + [f"avail_{a}" for a in ACTUATOR_NAMES])
OBS_NAMES = READING_NAMES + EXTRA_NAMES
OBS_DIM = len(OBS_NAMES)
IDX = {n: i for i, n in enumerate(OBS_NAMES)}
PREV_SLICE = slice(IDX["prev_ph_up"], IDX["prev_cooler"] + 1)
AVAIL_SLICE = slice(IDX["avail_ph_up"], IDX["avail_cooler"] + 1)
STALENESS_CAP_H = 12.0
DLI_CENTRE, DLI_HALF = 25.0, 25.0        # mol/m2/day
HEAT_DOSE_FULL = 3000.0                  # degree-hours above the bolting base at cue = +1
UMOL_PER_J_PAR = 4.57


def read_sensors(truth: dict, camera_readings: dict, sensor_cfg, rng, bias: dict | None = None) -> dict:
    """Noisy physical readings from the true values (camera values are already noisy).

    ``bias`` adds a fixed offset per reading (the disturbance channel's sensor-bias hook).
    """
    sd = sensor_cfg.noise_std
    r = {
        "co2": truth["co2"] + rng.normal(0, sd["co2"]),
        "humidity": truth["humidity"] + rng.normal(0, sd["humidity"]),
        "temperature": truth["temperature"] + rng.normal(0, sd["temperature"]),
        "pH": truth["pH"] + rng.normal(0, sd["pH"]),
        "EC": truth["EC"] + rng.normal(0, sd["EC"]),
        "water_temp": truth["water_temp"] + rng.normal(0, sd["water_temp"]),
        "ldr": truth["ldr"] * (1.0 + rng.normal(0, sd["ldr_rel"])),
        "volume": truth["volume"] + rng.normal(0, sd["volume"]),
        "outdoor_temperature": truth["outdoor_temperature"] + rng.normal(0, sd["outdoor_temperature"]),
        "outdoor_humidity": truth["outdoor_humidity"] + rng.normal(0, sd["outdoor_humidity"]),
    }
    if bias:
        for k, v in bias.items():
            r[k] = r[k] + v
    r["humidity"] = min(max(r["humidity"], 0.0), 100.0)
    r["outdoor_humidity"] = min(max(r["outdoor_humidity"], 0.0), 100.0)
    for k in ("EC", "ldr", "volume", "co2"):
        r[k] = max(r[k], 0.0)
    r.update(camera_readings)
    return r


class RigLog:
    """Quality cues the rig computes from its own (noisy) readings: 24 h DLI and heat dose."""

    def __init__(self, bolting_base_C: float):
        self.base = bolting_base_C
        self.reset()

    def reset(self):
        self.dli_mol = 0.0
        self.degree_hours = 0.0

    def update(self, readings: dict, dt_h: float):
        dli_now = max(readings["ldr"], 0.0) * UMOL_PER_J_PAR * 86400.0 / 1e6
        self.dli_mol += (dli_now - self.dli_mol) * min(dt_h / 24.0, 1.0)
        self.degree_hours += max(readings["temperature"] - self.base, 0.0) * dt_h


def build_observation(readings: dict, capacity_L: float, hour: float, progress: float,
                      prev_action, staleness_h: float, dli_mol: float, degree_hours: float,
                      availability) -> np.ndarray:
    vals = []
    for name in READING_NAMES:
        if name == "volume":
            vals.append(2.0 * readings[name] / capacity_L - 1.0)
        else:
            centre, half = ALL_SCALES[name]
            vals.append((readings[name] - centre) / half)
    angle = 2.0 * math.pi * hour / 24.0
    vals += [math.sin(angle), math.cos(angle), 2.0 * progress - 1.0]
    vals += [2.0 * float(a) - 1.0 for a in prev_action]
    vals.append(2.0 * min(staleness_h, STALENESS_CAP_H) / STALENESS_CAP_H - 1.0)
    vals += [(dli_mol - DLI_CENTRE) / DLI_HALF, 2.0 * min(degree_hours / HEAT_DOSE_FULL, 1.0) - 1.0]
    vals += [2.0 * float(a) - 1.0 for a in availability]
    return np.clip(np.array(vals, dtype=np.float32), -1.0, 1.0)


def decode_observation(obs, capacity_L: float = 60.0) -> dict:
    """Inverse of ``build_observation`` (within clipping), for rule-based controllers."""
    out = {}
    for name in READING_NAMES:
        i = IDX[name]
        if name == "volume":
            out[name] = (float(obs[i]) + 1.0) / 2.0 * capacity_L
        else:
            centre, half = ALL_SCALES[name]
            out[name] = float(obs[i]) * half + centre
    out["hour"] = (math.degrees(math.atan2(obs[IDX["hour_sin"]], obs[IDX["hour_cos"]])) / 15.0) % 24.0
    out["crop_progress"] = (float(obs[IDX["crop_progress"]]) + 1.0) / 2.0
    out["prev_action"] = (np.asarray(obs[PREV_SLICE]) > 0).astype(np.int8)
    out["dli_24h"] = float(obs[IDX["dli_24h"]]) * DLI_HALF + DLI_CENTRE
    out["heat_dose_degree_h"] = (float(obs[IDX["heat_dose"]]) + 1.0) / 2.0 * HEAT_DOSE_FULL
    out["available"] = (np.asarray(obs[AVAIL_SLICE]) > 0).astype(np.int8)
    return out


def lamp_compensated_par(s: dict, lamp_par_W_m2: float) -> float:
    """Sunlight PAR at the crop: the LDR reading minus the lamp's known contribution."""
    return max(s["ldr"] - float(s["prev_action"][ACTUATOR_NAMES.index("light")]) * lamp_par_W_m2, 0.0)
