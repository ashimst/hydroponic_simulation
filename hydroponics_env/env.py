"""HydroponicsEnv: sunlit Dhulikhel lettuce greenhouse with on/off actuators."""
from __future__ import annotations

import copy

import gymnasium as gym
import numpy as np
from gymnasium.spaces import Box, MultiBinary

from . import climate, crop, dynamics as dyn, objectives, reservoir, sensors, vision
from .config import RANDOMIZED, EnvConfig
from .quality import QualityTracker, grade
from .weather import EpisodeWeather, WeatherRecord, load_weather

PH_UP, PH_DOWN, EC_UP, INLET, EXHAUST, LIGHT, HEATER, WATER_UP, COOLER = range(sensors.N_ACT)
_WEATHER_CACHE: dict = {}


class HydroponicsEnv(gym.Env):
    """One lettuce crop cycle (transplant -> harvest) in a sunlit greenhouse.

    Action: ``MultiBinary(9)`` = [ph_up, ph_down, ec_up, inlet_fan, exhaust_fan,
    light, heater, water_up, cooler]. Pumps fire one pulse per step when on; fans,
    light, heater and the evaporative cooler stay in their state for the whole step.

    Observation: ``Box(-1, 1, (26,))``, see ``sensors.OBS_NAMES``.

    Reward: ``objectives.scalarise(info["objectives"], weights)``. The four
    per-step objective increments (yield, quality, energy, resources) are
    always in ``info["objectives"]``; ``set_weights`` changes the preference.
    Running per-cycle totals are in ``info["totals"]``.

    ``reset(options=...)`` accepts ``start_index`` (row in the weather record),
    ``start_doy`` (day of year) and ``year`` to pin the start. ``years`` limits
    random starts to those weather years (train / held-out evaluation split).
    """

    metadata = {"render_modes": ["human"]}

    def __init__(self, config: EnvConfig | None = None, seed: int | None = None,
                 weather: WeatherRecord | str | None = None, weights=None, years=None):
        super().__init__()
        self.base_config = config or EnvConfig()
        self.set_weights(objectives.DEFAULT_WEIGHTS if weights is None else weights)
        self.years = None if years is None else set(int(y) for y in years)
        if isinstance(weather, WeatherRecord):
            self.weather_record = weather
        else:
            key = str(weather)
            if key not in _WEATHER_CACHE:
                _WEATHER_CACHE[key] = load_weather(weather)
            self.weather_record = _WEATHER_CACHE[key]

        sim = self.base_config.sim
        self.dt_s = sim.dt_minutes * 60.0
        self.max_steps = int(round(sim.cycle_days * 24 * 60 / sim.dt_minutes))
        self.action_space = MultiBinary(sensors.N_ACT)
        self.observation_space = Box(-1.0, 1.0, shape=(sensors.OBS_DIM,), dtype=np.float32)
        self._seed_rngs(seed)

    def set_weights(self, weights):
        """Preference over (yield, quality, energy, resources); normalised to sum 1."""
        self.weights = objectives.validate_weights(weights)

    # ------------------------------------------------------------------ setup
    def _seed_rngs(self, seed):
        ss = np.random.SeedSequence(seed)
        phys, noise = ss.spawn(2)
        self._phys_rng = np.random.default_rng(phys)
        self._noise_rng = np.random.default_rng(noise)

    def _episode_config(self) -> EnvConfig:
        cfg = copy.deepcopy(self.base_config)
        if cfg.sim.domain_randomization:
            s = cfg.sim.randomization_scale
            for section, attr in RANDOMIZED:
                obj = getattr(cfg, section)
                setattr(obj, attr, getattr(obj, attr) * self._phys_rng.uniform(1 - s, 1 + s))
            cfg.greenhouse.transmissivity = min(cfg.greenhouse.transmissivity, 0.95)
        return cfg

    def _pick_start(self, options) -> int:
        rec, n_hours = self.weather_record, int(self.max_steps * self.dt_s / 3600) + 2
        last_ok = len(rec) - n_hours - 1
        candidates = np.flatnonzero(rec.hour[:last_ok] == 6)  # transplant at 06:00
        if options and "start_index" in options:
            return int(options["start_index"])
        years = {int(options["year"])} if options and "year" in options else self.years
        if years:
            in_years = candidates[np.isin(rec.year[candidates], list(years))]
            candidates = in_years if len(in_years) else candidates
        if options and "start_doy" in options:
            doy_match = candidates[rec.doy[candidates] == int(options["start_doy"])]
            candidates = doy_match if len(doy_match) else candidates
        return int(self._phys_rng.choice(candidates))

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        if seed is not None:
            self._seed_rngs(seed)
        self.cfg = self._episode_config()
        start = self._pick_start(options)
        self.weather = EpisodeWeather(self.weather_record, start,
                                      int(self.max_steps * self.dt_s / 3600) + 2)
        self.co2_out_kg = self.cfg.sim.outdoor_co2_ppm * climate.PPM_TO_KG_M3

        c, res = self.cfg.crop, self.cfg.reservoir
        T_out, rh_out, _ = self.weather.at(0.0)
        V0 = 0.9 * res.capacity_L
        self.x = [T_out, climate.vapour_density(T_out, rh_out), self.co2_out_kg,
                  c.init_nsdw, c.init_sdw, V0, 1.4 * V0, 6.0, T_out + 2.0, 1.0, 0.7]
        self.t_h = 0.0
        self.step_count = 0
        self.prev_action = np.zeros(sensors.N_ACT, dtype=np.int8)
        self.quality = QualityTracker(self.cfg.quality)
        self.quality.reset(self.x[dyn.HEALTH], self.x[dyn.GREEN])
        self.camera = vision.Camera(self.cfg.sensors)
        self.camera.reset(0.0, self._camera_truth(), self._noise_rng)
        _, self.diag = dyn.derivatives(self.cfg, self.x, [0, 0, 0, 0, 0], self.weather.at(0.0), self.co2_out_kg)
        self._fresh_weight_g = self._fresh_weight_per_plant()
        self._quality = self.quality.value
        self._marketable_g = self._fresh_weight_g * grade(self.cfg.quality, self._quality)
        self.totals = {"marketable_g": self._marketable_g, "quality": self._quality,
                       "energy_kwh": 0.0, "resource_units": 0.0}
        return self._observe(), {"start_doy": self.weather.start_doy, "weather_source": self.weather_record.source}

    # ------------------------------------------------------------------ step
    def step(self, action):
        a = (np.asarray(action, dtype=np.float64).reshape(sensors.N_ACT) > 0.5).astype(np.int8)
        act = self.cfg.actuators

        x = list(self.x)
        x[dyn.VOL], x[dyn.NEC], x[dyn.PH], used = reservoir.apply_pulses(
            self.cfg.reservoir, act, x[dyn.VOL], x[dyn.NEC], x[dyn.PH],
            a[PH_UP], a[PH_DOWN], a[EC_UP], a[WATER_UP])
        x = dyn._clip(x)
        held = [float(a[INLET]), float(a[EXHAUST]), float(a[LIGHT]), float(a[HEATER]), float(a[COOLER])]
        self.x = dyn.integrate(self.cfg, x, held, self.weather.at, self.t_h, self.dt_s, self.co2_out_kg)
        self.t_h += self.dt_s / 3600.0
        self.step_count += 1

        w = self.weather.at(self.t_h)
        _, self.diag = dyn.derivatives(self.cfg, self.x, held, w, self.co2_out_kg)
        self.camera.update(self.t_h, self.diag["par"], self._camera_truth(), self._noise_rng)
        used["cooler_water_L"] = self.diag["cooler_water_L_h"] * self.dt_s / 3600.0
        used["water_L"] += used["cooler_water_L"]          # mains water: reservoir top-up + cooler pad

        energy = self._energy_kWh(a)
        fw = self._fresh_weight_per_plant()
        growth = fw - self._fresh_weight_g
        self._fresh_weight_g = fw
        switches = int(np.sum(a != self.prev_action))
        self.prev_action = a

        terminated = bool(self.x[dyn.HEALTH] < self.cfg.sim.health_dead)
        truncated = bool(self.step_count >= self.max_steps)
        q_info = self.quality.update(self.dt_s / 3600.0, self.diag["par"], self.diag["rh"], self.diag["EC"],
                                     self.diag["vpd"], self.x[dyn.T_AIR], growth, fw, self.x[dyn.HEALTH], self.x[dyn.GREEN])
        increments = self._objective_increments(energy, used, terminated)
        info = self._info(a, w, energy, used, growth, switches)
        info.update(q_info)
        info["crop_dead"] = terminated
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
        c = self.cfg.crop
        dry_g = (self.x[dyn.NSDW] + self.x[dyn.SDW]) * c.crop_area_m2 * 1000.0 / c.n_plants
        return dry_g / c.dry_matter_fraction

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
        return {"co2": self.x[dyn.CO2] / climate.PPM_TO_KG_M3, "humidity": self.diag["rh"],
                "temperature": self.x[dyn.T_AIR], "pH": self.x[dyn.PH], "EC": self.diag["EC"],
                "water_temp": self.x[dyn.T_WATER], "ldr": self.diag["par"], "volume": self.x[dyn.VOL]}

    def _observe(self) -> np.ndarray:
        self.readings = sensors.read_sensors(self._truth(), self.camera.readings,
                                             self.cfg.sensors, self._noise_rng)
        hour = (self.weather.start_hour + self.t_h) % 24.0
        return sensors.build_observation(self.readings, self.cfg.reservoir.capacity_L, hour,
                                         self.step_count / self.max_steps, self.prev_action,
                                         self.camera.staleness_h(self.t_h),
                                         self.quality.dli_mol, self.quality.bolting)

    def _info(self, a, w, energy, used, growth, switches) -> dict:
        truth, d, c = self._truth(), self.diag, self.cfg.crop
        cam = self._camera_truth()
        info = {
            # true state
            "pH": truth["pH"], "EC": truth["EC"], "co2": truth["co2"], "temperature": truth["temperature"],
            "humidity": truth["humidity"], "vpd": d["vpd"], "health": self.x[dyn.HEALTH],
            "greenness": self.x[dyn.GREEN], "pixel_area": cam["pixel_area"],
            "water_temp": truth["water_temp"], "volume_L": truth["volume"], "par": d["par"],
            # crop
            "fresh_weight_g_per_plant": self._fresh_weight_g,
            "growth_g_per_plant": growth,
            "leaf_area_cm2_per_plant": crop.leaf_area_index(c, self.x[dyn.SDW]) * c.crop_area_m2 / c.n_plants * 1e4,
            "root_zone_factor": d["f_root"], "stress": d["stress"],
            **{f"root_{k}": v for k, v in d["root_zone"].items()},
            **{f"stress_{k}": v for k, v in d["stress_parts"].items()},
            "transpiration_L_h": d["transpiration_L_h"], "ventilation_m3_h": d["ventilation_m3_h"],
            "cooler_supply_C": d["cooler_supply_C"],
            # resources
            "energy_kWh": energy["total"], **{f"energy_{k}_kWh": v for k, v in energy.items() if k != "total"},
            **used, "switches": switches,
            # actuators and context
            **{f"act_{n}": int(v) for n, v in zip(sensors.ACTUATOR_NAMES, a)},
            "outdoor_temp": w[0], "outdoor_rh": w[1], "outdoor_solar": w[2],
            "hour": (self.weather.start_hour + self.t_h) % 24.0, "day": self.t_h / 24.0,
            "step": self.step_count,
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
        """True physical state, for privileged controllers and diagnostics."""
        return {**self._truth(), "health": self.x[dyn.HEALTH], "vpd": self.diag["vpd"],
                "hour": (self.weather.start_hour + self.t_h) % 24.0,
                "fresh_weight_g": self._fresh_weight_g}
