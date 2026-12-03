"""HydroponicsEnv: sunlit lettuce greenhouse with on/off actuators.

One episode is one crop cycle (transplant -> harvest), 35 days in 15-min steps.

Action: ``MultiBinary(9)`` = [ph_up, ph_down, ec_up, inlet_fan, exhaust_fan,
light, heater, water_up, cooler]. Pumps fire one pulse per step when on; fans,
light, heater and the evaporative cooler hold their state for the whole step.
An actuator marked unavailable (``set_availability``) is forced off. A mechanical
low-level float valve forces the water top-up on whenever the true tank level is
below ``reservoir.float_valve_fraction`` of capacity (whatever the controller says).

Observation: ``Box(-1, 1, (OBS_DIM,))``, layout in ``sensors.OBS_NAMES``.

Reward: ``objectives.scalarise(info["objectives"], weights)`` minus
``CROP_LOSS_PENALTY`` on the step the crop dies. Shield penalties are added by
the shield wrapper (experiments/envs.py).

Data split (``split=``): weather years are divided chronologically
(``SPLITS``); every episode window lies entirely inside its split.
``reset(options=...)`` accepts ``start_index`` (row in the weather record),
``year`` and ``start_doy`` to pin the start.

Hooks for robustness studies (all neutral by default, and neutral means
bit-identical results): ``set_disturbance`` (heat, moisture, leak, uptake,
sensor bias), ``set_availability`` (actuator mask), ``set_sensor_transform``
(sensor faults), ``camera.dropout``; ``get_state``/``set_state`` snapshot the
whole simulator.
"""
from __future__ import annotations

import copy
import hashlib
import json

import gymnasium as gym
import numpy as np
from gymnasium.spaces import Box, MultiBinary

from . import climate, crop, dynamics as dyn, objectives, reservoir, sensors, vision
from .config import EnvConfig, parameters, randomize
from .quality import QualityTracker, grade
from .site import CP_WATER
from .weather import EpisodeWeather, WeatherRecord, load_weather, site_csv

ENV_VERSION = "1.0"
PH_UP, PH_DOWN, EC_UP, INLET, EXHAUST, LIGHT, HEATER, WATER_UP, COOLER = range(sensors.N_ACT)
SPLITS = {"train": (2019, 2020, 2021), "val": (2022,), "test": (2023,), "hot": (2024,)}
TRANSPLANT_HOUR = 6
_WEATHER_CACHE: dict = {}


def weather_for(cfg: EnvConfig, weather=None) -> WeatherRecord:
    if isinstance(weather, WeatherRecord):
        return weather
    path = weather or cfg.site.weather_csv or site_csv(cfg.site.name)
    key = str(path)
    if key not in _WEATHER_CACHE:
        _WEATHER_CACHE[key] = load_weather(path)
    return _WEATHER_CACHE[key]


def config_hash(cfg: EnvConfig) -> str:
    """Hash of every parameter value: identifies a simulator configuration."""
    items = [(s, n, v if not isinstance(v, dict) else sorted(v.items())) for s, n, v, _ in parameters(cfg)]
    return hashlib.sha256(json.dumps(items, default=str).encode()).hexdigest()[:12]


class HydroponicsEnv(gym.Env):
    metadata = {"render_modes": ["human"]}

    def __init__(self, config: EnvConfig | None = None, seed: int | None = None,
                 weather: WeatherRecord | str | None = None, weights=None, split: str | None = None,
                 years=None):
        super().__init__()
        self.base_config = config or EnvConfig()
        self.set_weights(objectives.DEFAULT_WEIGHTS if weights is None else weights)
        self.weather_record = weather_for(self.base_config, weather)
        if years is not None:
            self.years = tuple(int(y) for y in years)
        elif split is not None:
            self.years = SPLITS[split]
        else:
            self.years = None
        self.split = split
        sim = self.base_config.sim
        self.dt_s = sim.dt_minutes * 60.0
        self.max_steps = int(round(sim.cycle_days * 24 * 60 / sim.dt_minutes))
        self.n_hours = int(self.max_steps * self.dt_s / 3600) + 2
        self.action_space = MultiBinary(sensors.N_ACT)
        self.observation_space = Box(-1.0, 1.0, shape=(sensors.OBS_DIM,), dtype=np.float32)
        self.availability = np.ones(sensors.N_ACT, dtype=np.int8)
        self.disturbance = dict(dyn.ZERO_DISTURBANCE)
        self.sensor_bias: dict = {}
        self.sensor_transform = None
        self._seed_rngs(seed)

    # ------------------------------------------------------------------ settings
    def set_weights(self, weights):
        self.weights = objectives.validate_weights(weights)

    def set_availability(self, available):
        self.availability = np.asarray(available, dtype=np.int8).reshape(sensors.N_ACT)

    def set_disturbance(self, heat_W=0.0, moisture_kg_s=0.0, leak_m3_s=0.0, uptake_mult=1.0, sensor_bias=None):
        """Disturbance channel (rig units). Takes effect immediately (also mid-episode)."""
        self.disturbance = {"heat_W": float(heat_W), "moisture_kg_s": float(moisture_kg_s),
                            "leak_m3_s": float(leak_m3_s), "uptake_mult": float(uptake_mult)}
        self.sensor_bias = dict(sensor_bias or {})
        if hasattr(self, "model"):
            self.model.dist = dict(self.disturbance)

    def set_sensor_transform(self, fn):
        """``fn(readings: dict, t_h: float, rng) -> dict`` applied to every reading (sensor faults)."""
        self.sensor_transform = fn

    # ------------------------------------------------------------------ setup
    def _seed_rngs(self, seed):
        ss = np.random.SeedSequence(seed)
        phys, noise = ss.spawn(2)
        self._phys_rng = np.random.default_rng(phys)
        self._noise_rng = np.random.default_rng(noise)

    def valid_starts(self, years=None) -> np.ndarray:
        """Weather rows where a 06:00 transplant fits a whole cycle inside ``years``."""
        rec = self.weather_record
        last_ok = len(rec) - self.n_hours - 1
        idx = np.flatnonzero(rec.hour[:last_ok] == TRANSPLANT_HOUR)
        years = self.years if years is None else years
        if years:
            ys = list(years)
            idx = idx[np.isin(rec.year[idx], ys) & np.isin(rec.year[idx + self.n_hours], ys)]
            # contiguous: the window must not jump a missing year
            span = rec.year[idx + self.n_hours] - rec.year[idx]
            idx = idx[span <= 1]
        return idx

    def _pick_start(self, options) -> int:
        if options and "start_index" in options:
            return int(options["start_index"])
        years = (int(options["year"]),) if options and "year" in options else None
        candidates = self.valid_starts(years)
        if options and "start_doy" in options:
            match = candidates[self.weather_record.doy[candidates] == int(options["start_doy"])]
            candidates = match if len(match) else candidates
        if len(candidates) == 0:
            raise ValueError(f"no valid episode start in years {years or self.years}")
        return int(self._phys_rng.choice(candidates))

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        if seed is not None:
            self._seed_rngs(seed)
        cfg = self.base_config
        if cfg.sim.domain_randomization and cfg.sim.randomization_scale > 0:
            cfg = randomize(cfg, self._phys_rng)
        else:
            cfg = copy.deepcopy(cfg)
        self.cfg = cfg
        start = self._pick_start(options)
        self.weather = EpisodeWeather(self.weather_record, start, self.n_hours)
        self.model = dyn.Model(cfg, self.weather.soil_temp, self.disturbance)
        sp = self.model.sp

        c, res = cfg.crop, cfg.reservoir
        T_out, rh_out = self.weather.at(0.0)[:2]
        V0 = res.initial_fill_fraction * res.capacity_L
        N0 = res.initial_ec * V0
        P0 = N0 * res.phosphate_mmol_per_ec_L
        co2_M = reservoir.dissolved_co2_M(res, cfg.site.outdoor_co2_ppm, sp.P_kPa)
        A0 = reservoir.alkalinity_for_ph(res.initial_ph, P0, V0, co2_M)
        Tw0 = self.weather.soil_temp
        self.x = [T_out, 0.5 * (T_out + self.weather.soil_temp), climate.vapour_density(T_out, rh_out),
                  sp.co2_out_kg_m3, c.init_nsdw, c.init_sdw, V0, N0, P0, A0, CP_WATER * V0 * Tw0, 1.0, 0.7,
                  0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        self.model.pH = res.initial_ph
        self.model.solve_ph(self.x)
        self.t_h = 0.0
        self.step_count = 0
        self.prev_action = np.zeros(sensors.N_ACT, dtype=np.int8)
        self.quality = QualityTracker(cfg.quality)
        self.quality.reset(1.0, 0.7)
        self.rig_log = sensors.RigLog(cfg.quality.bolting_base_C)
        self.camera = vision.Camera(cfg.sensors)
        _, self.diag = self.model.derivatives(self.x, [0, 0, 0, 0, 0], self.weather.at(0.0), self.model.pH, True)
        self.camera.reset(0.0, self._camera_truth(), self._noise_rng)
        self._fresh_weight_g = self._fresh_weight_per_plant()
        self._quality = self.quality.value
        self._marketable_g = self._fresh_weight_g * grade(cfg.quality, self._quality)
        self.totals = {"marketable_g": self._marketable_g, "quality": self._quality,
                       "energy_kwh": 0.0, "resource_units": 0.0}
        return self._observe(), {"start_doy": self.weather.start_doy, "start_year": self.weather.start_year,
                                 "start_index": start, "weather_source": self.weather_record.source}

    # ------------------------------------------------------------------ step
    def step(self, action):
        a = (np.asarray(action, dtype=np.float64).reshape(sensors.N_ACT) > 0.5).astype(np.int8)
        # mechanical float valve: opens on the true level whatever the controller commands
        float_valve = int(self.x[dyn.VOL] < self.cfg.reservoir.float_valve_fraction * self.cfg.reservoir.capacity_L
                          and not a[WATER_UP])
        if float_valve:
            a[WATER_UP] = 1
        a = a * self.availability
        cfg, act = self.cfg, self.cfg.actuators
        x = list(self.x)
        x_prev = list(self.x)

        tank = {"V": x[dyn.VOL], "N": x[dyn.NEC], "P": x[dyn.PHOS], "ALK": x[dyn.ALK], "H": x[dyn.H_W]}
        tank, used, pulse_heat = reservoir.apply_pulses(cfg.reservoir, act, tank, a[PH_UP], a[PH_DOWN], a[EC_UP],
                                                        a[WATER_UP], self.weather.soil_temp)
        x[dyn.VOL], x[dyn.NEC], x[dyn.PHOS], x[dyn.ALK], x[dyn.H_W] = (tank["V"], tank["N"], tank["P"],
                                                                     tank["ALK"], tank["H"])
        x[dyn.A_HEAT] += pulse_heat
        x = dyn.clip(x)
        held = [float(a[INLET]), float(a[EXHAUST]), float(a[LIGHT]), float(a[HEATER]), float(a[COOLER])]
        w_mid = self.weather.at(self.t_h + self.dt_s / 7200.0)
        self.x = self.model.integrate(x, held, self.weather.at, self.t_h, self.dt_s)
        self.t_h += self.dt_s / 3600.0
        self.step_count += 1

        w = self.weather.at(self.t_h)
        _, self.diag = self.model.derivatives(self.x, held, w, self.model.pH, True)
        self.camera.update(self.t_h, self.diag["par"], self._camera_truth(), self._noise_rng)
        Q_c, _, chi_sup = climate.cooler_supply(act, self.model.sp, held[dyn.COOLER], w_mid[0], w_mid[1])
        used["cooler_water_L"] = Q_c * max(chi_sup - climate.vapour_density(w_mid[0], w_mid[1]), 0.0) * self.dt_s
        used["water_L"] += used["cooler_water_L"]          # mains water: tank top-up + cooler pad

        energy = self._energy_kWh(a)
        fw = self._fresh_weight_per_plant()
        growth = fw - self._fresh_weight_g
        self._fresh_weight_g = fw
        switches = int(np.sum(a != self.prev_action))
        self.prev_action = a

        terminated = bool(self.x[dyn.HEALTH] < cfg.sim.health_dead)
        truncated = bool(self.step_count >= self.max_steps)
        d = self.diag
        q_info = self.quality.update(self.dt_s / 3600.0, d["E_leaf_kg_m2s"], d["rh"], d["EC"], self.x[dyn.T_AIR],
                                     d["stress"], growth, fw, self.x[dyn.HEALTH], self.x[dyn.GREEN])
        increments = self._objective_increments(energy, used, terminated)
        info = self._info(a, w, energy, used, growth, switches, x_prev)
        info.update(q_info)
        info["crop_dead"] = terminated
        info["float_valve"] = float_valve
        info["objectives"] = increments
        info["totals"] = dict(self.totals)
        reward = objectives.scalarise(increments, self.weights) - (objectives.CROP_LOSS_PENALTY if terminated else 0.0)
        info["reward_total"] = reward
        return self._observe(), reward, terminated, truncated, info

    def _objective_increments(self, energy, used, dead) -> np.ndarray:
        """Per-plant increments: marketable g, quality, -kWh, -resource units (no currency)."""
        n = self.cfg.crop.n_plants
        rel = self.cfg.resources.relative_cost
        kwh = energy["total"] / n
        units = sum(used[k] * rel[k] for k in rel) / n
        Q = 0.0 if dead else self.quality.value
        marketable = 0.0 if dead else self._fresh_weight_g * grade(self.cfg.quality, Q)
        inc = np.array([marketable - self._marketable_g, Q - self._quality, -kwh, -units])
        self._marketable_g, self._quality = marketable, Q
        self.totals.update(marketable_g=marketable, quality=Q,
                           energy_kwh=self.totals["energy_kwh"] + kwh,
                           resource_units=self.totals["resource_units"] + units)
        return inc

    # --------------------------------------------------------------- helpers
    def _camera_truth(self):
        return vision.true_indices(self.cfg.crop, self.x[dyn.SDW], self.x[dyn.HEALTH], self.x[dyn.GREEN],
                                   self.quality.tipburn)

    def _fresh_weight_per_plant(self) -> float:
        """Marketable head fresh weight (shoot only), g/plant."""
        c = self.cfg.crop
        shoot = crop.shoot_dry_kg_m2(c, self.x[dyn.NSDW], self.x[dyn.SDW])
        return shoot * self.model.crop_area * 1000.0 / c.n_plants / c.dry_matter_fraction

    def _energy_kWh(self, a) -> dict:
        act, h = self.cfg.actuators, self.dt_s / 3600.0
        e = {
            "fans": (a[INLET] + a[EXHAUST]) * act.fan_power_W * h / 1000.0,
            "heater": a[HEATER] * act.heater_power_W * h / 1000.0,
            "cooler": a[COOLER] * act.cooler_power_W * h / 1000.0,
            "light": a[LIGHT] * act.lamp_power_W * h / 1000.0,
            "pumps": ((a[PH_UP] + a[PH_DOWN] + 3 * a[EC_UP]) * act.dosing_pump_power_W * act.dosing_pulse_s
                      + a[WATER_UP] * act.water_pump_power_W * act.refill_pulse_s) / 3.6e6,
        }
        e["total"] = sum(e.values())
        return e

    def _truth(self) -> dict:
        w = self.weather.at(self.t_h)
        return {"co2": self.diag["co2_ppm"], "humidity": self.diag["rh"],
                "temperature": self.x[dyn.T_AIR], "pH": self.model.pH, "EC": self.diag["EC"],
                "water_temp": self.diag["water_temp"], "ldr": self.diag["par"], "volume": self.x[dyn.VOL],
                "outdoor_temperature": w[0], "outdoor_humidity": w[1]}

    def _observe(self) -> np.ndarray:
        r = sensors.read_sensors(self._truth(), self.camera.readings, self.cfg.sensors, self._noise_rng,
                                 self.sensor_bias)
        if self.sensor_transform is not None:
            r = self.sensor_transform(r, self.t_h, self._noise_rng)
        self.readings = r
        if self.step_count > 0:
            self.rig_log.update(r, self.dt_s / 3600.0)
        hour = (self.weather.start_hour + self.t_h) % 24.0
        return sensors.build_observation(r, self.cfg.reservoir.capacity_L, hour,
                                         self.step_count / self.max_steps, self.prev_action,
                                         self.camera.staleness_h(self.t_h), self.rig_log.dli_mol,
                                         self.rig_log.degree_hours, self.availability)

    def _info(self, a, w, energy, used, growth, switches, x_prev) -> dict:
        d, c = self.diag, self.cfg.crop
        x = self.x
        info = {
            "pH": self.model.pH, "EC": d["EC"], "co2": d["co2_ppm"], "temperature": x[dyn.T_AIR],
            "T_mass": x[dyn.T_MASS], "humidity": d["rh"], "vpd": d["vpd"], "health": x[dyn.HEALTH],
            "greenness": x[dyn.GREEN], "pixel_area": d["cover"], "water_temp": d["water_temp"],
            "volume_L": x[dyn.VOL], "par": d["par"], "lamp_par": d["lamp_par"], "LAI": d["LAI"],
            "fresh_weight_g_per_plant": self._fresh_weight_g, "growth_g_per_plant": growth,
            "root_zone_factor": d["f_root"], "stress": d["stress"],
            **{f"root_{k}": v for k, v in d["root_zone"].items()},
            **{f"stress_{k}": v for k, v in d["stress_parts"].items()},
            "transpiration_L": x[dyn.A_TRANSP] - x_prev[dyn.A_TRANSP],
            "ventilation_m3_h": d["ventilation_m3_h"], "cooler_supply_C": d["cooler_supply_C"],
            "air_speed": d["air_speed"], "r_s": d["r_s"], "r_b": d["r_b"],
            "energy_house_kWh": energy["total"], **{f"energy_{k}_kWh": v for k, v in energy.items() if k != "total"},
            **used, "switches": switches,
            **{f"act_{n}": int(v) for n, v in zip(sensors.ACTUATOR_NAMES, a)},
            "outdoor_temp": w[0], "outdoor_rh": w[1], "outdoor_solar": w[2], "wind": w[3], "cloud": w[4],
            "hour": (self.weather.start_hour + self.t_h) % 24.0, "day": self.t_h / 24.0, "step": self.step_count,
        }
        return info

    def render(self):
        i = self.readings
        print(f"day {self.t_h / 24:5.2f} | T {i['temperature']:5.1f}C RH {i['humidity']:4.0f}% "
              f"CO2 {i['co2']:5.0f} | pH {i['pH']:.2f} EC {i['EC']:.2f} Tw {i['water_temp']:4.1f} "
              f"V {i['volume']:4.1f}L | area {i['pixel_area']:.2f} green {i['greenness']:.2f} "
              f"health {i['health_index']:.2f} | FW {self._fresh_weight_g:6.1f} g")

    @property
    def state(self) -> dict:
        """True physical state, for privileged controllers and diagnostics (same keys as the readings)."""
        s = dict(self._truth())
        s.update({"health": self.x[dyn.HEALTH], "vpd": self.diag["vpd"],
                  "hour": (self.weather.start_hour + self.t_h) % 24.0, "fresh_weight_g": self._fresh_weight_g,
                  "prev_action": self.prev_action.copy(), "available": self.availability.copy(),
                  "dli_24h": self.rig_log.dli_mol, "heat_dose_degree_h": self.quality.degree_hours,
                  "crop_progress": self.step_count / self.max_steps})
        s["ldr"] = self.diag["par"]
        return s

    # ------------------------------------------------------------------ snapshot
    def get_state(self) -> dict:
        """Everything needed to resume this episode exactly (for MPC and debugging)."""
        return copy.deepcopy({
            "x": self.x, "t_h": self.t_h, "step_count": self.step_count, "prev_action": self.prev_action,
            "pH": self.model.pH, "quality": self.quality.state(), "rig_log": (self.rig_log.dli_mol,
                                                                               self.rig_log.degree_hours),
            "camera": (self.camera.readings, self.camera.last_capture_h, self.camera.bias, self.camera.dropout),
            "fw": self._fresh_weight_g, "q": self._quality, "m": self._marketable_g, "totals": self.totals,
            "diag": self.diag, "readings": self.readings,
            "rng": (self._phys_rng.bit_generator.state, self._noise_rng.bit_generator.state),
        })

    def set_state(self, s: dict):
        s = copy.deepcopy(s)
        self.x, self.t_h, self.step_count, self.prev_action = s["x"], s["t_h"], s["step_count"], s["prev_action"]
        self.model.pH = s["pH"]
        self.quality.load(s["quality"])
        self.rig_log.dli_mol, self.rig_log.degree_hours = s["rig_log"]
        self.camera.readings, self.camera.last_capture_h, self.camera.bias, self.camera.dropout = s["camera"]
        self._fresh_weight_g, self._quality, self._marketable_g = s["fw"], s["q"], s["m"]
        self.totals, self.diag, self.readings = s["totals"], s["diag"], s["readings"]
        self._phys_rng.bit_generator.state, self._noise_rng.bit_generator.state = s["rng"]
