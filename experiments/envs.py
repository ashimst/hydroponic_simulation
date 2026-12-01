"""Environment factory and wrappers: the env exactly as each arm sees it."""
from __future__ import annotations

import math
import warnings
from functools import lru_cache

import gymnasium as gym
import numpy as np
from gymnasium.spaces import Box, MultiDiscrete

from controllers import RuleBased, RuleSetpoints
from hydroponics_env import EnvConfig, HydroponicsEnv, decode_observation
from hydroponics_env.config import SimConfig
from hydroponics_env.objectives import DEFAULT_WEIGHTS
from hydroponics_env.sensors import N_ACT, OBS_NAMES, SENSOR_NAMES
from hydroponics_env.weather import load_weather


warnings.filterwarnings("ignore", message=".*SYNTHETIC.*")

PH_UP, PH_DOWN, EC_UP, INLET, EXHAUST, LIGHT, HEATER, WATER_UP, COOLER = range(N_ACT)
SMOKE_CYCLE_DAYS = 0.5
TREND_ENTRIES = list(SENSOR_NAMES)       # sensors + camera (not time, actions, staleness, cues)


@lru_cache(maxsize=1)
def weather_split():
    """(train years, held-out evaluation year): the last year in the record is held out."""
    years = load_weather().years
    if len(years) < 2:
        warnings.warn("weather record has one year: training and evaluation share it")
        return tuple(years), years[-1]
    return tuple(years[:-1]), years[-1]


# ---- wrappers ---------------------------------------------------------------------------
class _ObsTracking(gym.Wrapper):
    """Keeps the latest observation decoded into sensor units."""

    def _capacity(self):
        return self.env.unwrapped.cfg.reservoir.capacity_L if hasattr(self.env.unwrapped, "cfg") else 60.0

    def reset(self, **kw):
        obs, info = self.env.reset(**kw)
        self.sensors = decode_observation(obs, self._capacity())
        return obs, info

    def _track(self, out):
        self.sensors = decode_observation(out[0], self._capacity())
        return out


class SafetyShield(_ObsTracking):
    """Blocks commands the sensors say would cause harm; deployable (sensor readings only)."""

    def step(self, action):
        a = (np.asarray(action).reshape(N_ACT) > 0.5).astype(np.int8)
        s, blocks = self.sensors, 0
        rules = [
            (PH_UP, a[PH_UP] and a[PH_DOWN]),          # never dose acid and base together
            (PH_DOWN, a[PH_UP] and a[PH_DOWN]),
            (PH_DOWN, s["pH"] < 5.4),
            (PH_UP, s["pH"] > 6.6),
            (EC_UP, s["EC"] > 2.2),
            (WATER_UP, s["volume"] > 0.95 * self._capacity()),
            (HEATER, s["temperature"] > 26.0),
            (COOLER, s["temperature"] < 18.0),          # no evaporative cooling of a cool house
            (COOLER, s["humidity"] > 90.0),             # ... or of saturated air (wets the crop)
        ]
        for idx, cond in rules:
            if cond and a[idx]:
                a[idx] = 0
                blocks += 1
        obs, r, te, tr, info = self.env.step(a)
        info["shield_blocks"] = info.get("shield_blocks", 0) + blocks
        return self._track((obs, r, te, tr, info))


class ResidualOverRules(_ObsTracking):
    """Per actuator: 0 = follow the rule controller, 1 = force off, 2 = force on."""

    def __init__(self, env, setpoints: RuleSetpoints | None = None):
        super().__init__(env)
        self.action_space = MultiDiscrete([3] * N_ACT)
        self.rules = RuleBased(capacity_L=self._capacity(), setpoints=setpoints)

    def reset(self, **kw):
        self.rules.reset()
        return super().reset(**kw)

    def step(self, action):
        a = np.asarray(action).reshape(N_ACT)
        base = self.rules.decide(self.sensors)
        final = np.where(a == 0, base, a - 1).astype(np.int8)
        obs, r, te, tr, info = self.env.step(final)
        info["residual_overrides"] = int(np.sum(final != base))
        return self._track((obs, r, te, tr, info))


class TrendFeatures(gym.Wrapper):
    """Append clip(gain * (EMA_1h - EMA_6h)) per sensor: slow drifts visible in one observation."""

    def __init__(self, env, fast_h=1.0, slow_h=6.0, gain=5.0):
        super().__init__(env)
        dt_h = env.unwrapped.dt_s / 3600.0
        self.a_fast = 1.0 - math.exp(-dt_h / fast_h)
        self.a_slow = 1.0 - math.exp(-dt_h / slow_h)
        self.gain = gain
        self.idx = np.array([OBS_NAMES.index(n) for n in TREND_ENTRIES])
        n = env.observation_space.shape[0] + len(self.idx)
        self.observation_space = Box(-1.0, 1.0, shape=(n,), dtype=np.float32)

    def _augment(self, obs):
        x = obs[self.idx].astype(np.float64)
        self.fast += self.a_fast * (x - self.fast)
        self.slow += self.a_slow * (x - self.slow)
        return np.concatenate([obs, np.clip(self.gain * (self.fast - self.slow), -1, 1)]).astype(np.float32)

    def reset(self, **kw):
        obs, info = self.env.reset(**kw)
        self.fast = obs[self.idx].astype(np.float64)
        self.slow = self.fast.copy()
        return self._augment(obs), info

    def step(self, action):
        obs, r, te, tr, info = self.env.step(action)
        return self._augment(obs), r, te, tr, info


class BinaryAsMultiDiscrete(gym.ActionWrapper):
    """MultiBinary(n) as MultiDiscrete([2]*n); sb3-contrib RecurrentPPO can't take MultiBinary."""

    def __init__(self, env):
        super().__init__(env)
        self.action_space = MultiDiscrete([2] * env.action_space.n)

    def action(self, action):
        return np.asarray(action, dtype=np.int8)


class ContinuousToBinary(gym.ActionWrapper):
    """Box(0, 1, (n,)) for continuous-action agents (SAC); each entry is on above 0.5."""

    def __init__(self, env):
        super().__init__(env)
        self.action_space = Box(0.0, 1.0, shape=(env.action_space.n,), dtype=np.float32)

    def action(self, action):
        return (np.asarray(action) > 0.5).astype(np.int8)


WRAPPERS = {"shield": SafetyShield, "residual": ResidualOverRules, "trend": TrendFeatures}


# ---- factory ------------------------------------------------------------------------------
def env_config(smoke: bool = False) -> EnvConfig:
    return EnvConfig(sim=SimConfig(cycle_days=SMOKE_CYCLE_DAYS if smoke else 35.0))


def make_env(arm, seed: int, smoke: bool = False, weights=None, train: bool = True):
    """``weights`` is the fixed preference w the env rewards (w . objectives).

    Training restricts start dates to the training years; evaluation pins the
    held-out year through ``reset(options={"year": ...})``.
    """
    train_years, _ = weather_split()
    w = DEFAULT_WEIGHTS if weights is None else weights
    env = HydroponicsEnv(env_config(smoke), seed=seed, weights=w, years=train_years if train else None)
    for name in arm.wrappers:
        env = WRAPPERS[name](env)
    if arm.agent == "sac":
        env = ContinuousToBinary(env)
    elif arm.agent == "rppo" and not isinstance(env.action_space, MultiDiscrete):
        env = BinaryAsMultiDiscrete(env)
    return env


def find_wrapper(env, cls):
    while isinstance(env, gym.Wrapper):
        if isinstance(env, cls):
            return env
        env = env.env
    return None
