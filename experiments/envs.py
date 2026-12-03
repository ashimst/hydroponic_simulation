"""Environment factory and wrappers: the env exactly as each arm sees it.

Every controller, classical or learned, runs behind the same ``SafetyShield``.
The shield blocks commands its sensor readings say would cause harm and charges
a fixed penalty per block (``SHIELD_PENALTY``, in normalised reward units), so a
learner cannot lean on the shield for free. Blocks are logged per actuator.

``ResidualOverRules`` turns a learner into a residual over the rig's rule
firmware: per actuator 0 = follow the rules, 1 = force off, 2 = force on. The
learner also *sees* the rules' proposed action (appended to the observation).
The rule controller is built at every reset from the episode's own rig
(capacity, lamp calibration), so scaled rigs are handled correctly.
"""
from __future__ import annotations

import json
import warnings
from pathlib import Path

import gymnasium as gym
import numpy as np
from gymnasium.spaces import Box, MultiDiscrete

from controllers import RuleBased, RuleSetpoints
from hydroponics_env import EnvConfig, HydroponicsEnv, decode_observation
from hydroponics_env.objectives import DEFAULT_WEIGHTS
from hydroponics_env.sensors import ACTUATOR_NAMES, N_ACT, OBS_DIM

warnings.filterwarnings("ignore", message=".*SYNTHETIC.*")

PH_UP, PH_DOWN, EC_UP, INLET, EXHAUST, LIGHT, HEATER, WATER_UP, COOLER = range(N_ACT)
SMOKE_CYCLE_DAYS = 0.5
SHIELD_PENALTY = 3e-5            # per blocked command (~5 % of a typical return at one block per hour)
FROZEN = Path(__file__).resolve().parents[1] / "frozen"


def rig_facts(env) -> dict:
    """What a technician configures on each controller: reservoir capacity and the lamp's PAR at the LDR."""
    u = env.unwrapped
    cfg = u.cfg if hasattr(u, "cfg") else u.base_config
    return {"capacity_L": cfg.reservoir.capacity_L,
            "lamp_par_W_m2": cfg.actuators.lamp_par_W_m2(cfg.crop.crop_area_m2) * cfg.sensors.lamp_ldr_calibration}


def residual_setpoints() -> RuleSetpoints:
    """The residual's base firmware: the tuned rules once frozen, else the defaults (smoke/G0)."""
    path = FROZEN / "rules_tuned.json"
    if path.exists():
        return RuleSetpoints(**json.loads(path.read_text(encoding="utf-8"))["setpoints"])
    return RuleSetpoints()


# ---- wrappers ---------------------------------------------------------------------------
class _ObsTracking(gym.Wrapper):
    """Keeps the latest observation decoded into sensor units."""

    def reset(self, **kw):
        obs, info = self.env.reset(**kw)
        self.facts = rig_facts(self.env)
        self.sensors = decode_observation(obs[:OBS_DIM], self.facts["capacity_L"])
        return obs, info

    def _track(self, out):
        self.sensors = decode_observation(out[0][:OBS_DIM], self.facts["capacity_L"])
        return out


class SafetyShield(_ObsTracking):
    """Blocks commands the sensors say would cause harm; deployable (sensor readings only)."""

    def __init__(self, env, penalty: float = SHIELD_PENALTY, enabled: bool = True):
        super().__init__(env)
        self.penalty, self.enabled = penalty, enabled

    def rules(self, a, s):
        return [
            (PH_UP, a[PH_UP] and a[PH_DOWN]),              # never dose acid and base together
            (PH_DOWN, a[PH_UP] and a[PH_DOWN]),
            (PH_DOWN, s["pH"] < 5.4),
            (PH_UP, s["pH"] > 6.6),
            (EC_UP, s["EC"] > 2.4),
            (WATER_UP, s["volume"] > 0.95 * self.facts["capacity_L"]),
            (HEATER, s["temperature"] > 26.0),
            (COOLER, a[HEATER] and a[COOLER]),             # heater-cooler interlock
            (COOLER, s["temperature"] < 18.0),             # no evaporative cooling of a cool house
            (COOLER, s["humidity"] > 90.0),                # ... or into saturated air (wets the crop)
        ]

    def step(self, action):
        a = (np.asarray(action).reshape(N_ACT) > 0.5).astype(np.int8)
        blocked = np.zeros(N_ACT, dtype=np.int32)
        if self.enabled:
            for idx, cond in self.rules(a, self.sensors):
                if cond and a[idx]:
                    a[idx] = 0
                    blocked[idx] += 1
        obs, r, te, tr, info = self.env.step(a)
        n = int(blocked.sum())
        info["shield_blocks"] = n
        for i, name in enumerate(ACTUATOR_NAMES):
            info[f"blocks_{name}"] = int(blocked[i])
        info["shield_penalty"] = self.penalty * n
        return self._track((obs, r - self.penalty * n, te, tr, info))


class ResidualOverRules(_ObsTracking):
    """Per actuator: 0 = follow the rule controller, 1 = force off, 2 = force on.

    Observation = env observation + the rules' proposed action (9 entries, +-1).
    """

    def __init__(self, env, setpoints: RuleSetpoints | None = None):
        super().__init__(env)
        self.setpoints = setpoints or residual_setpoints()
        self.action_space = MultiDiscrete([3] * N_ACT)
        n = env.observation_space.shape[0] + N_ACT
        self.observation_space = Box(-1.0, 1.0, shape=(n,), dtype=np.float32)

    def _augment(self, obs):
        self.base = self.rules.decide(self.sensors)
        return np.concatenate([obs, 2.0 * self.base.astype(np.float32) - 1.0]).astype(np.float32)

    def reset(self, **kw):
        obs, info = super().reset(**kw)
        self.rules = RuleBased(setpoints=self.setpoints, **self.facts)
        return self._augment(obs), info

    def step(self, action):
        a = np.asarray(action).reshape(N_ACT)
        final = np.where(a == 0, self.base, a - 1).astype(np.int8)
        obs, r, te, tr, info = self.env.step(final)
        info["residual_overrides"] = int(np.sum(final != self.base))
        self._track((obs, r, te, tr, info))
        return self._augment(obs), r, te, tr, info


class HealthShaping(gym.Wrapper):
    """Training-only potential-based shaping on crop health (Ng, Harada & Russell 1999).

    F = gamma * Phi(s') - Phi(s), Phi = kappa * health (Phi = 0 at a terminal crop loss).
    It leaves the optimal policy unchanged and evaluation never sees it (evaluation scores
    the objectives). Why it is needed: neglect (e.g. never topping up the tank) kills the
    crop weeks later, far beyond the ~2-day horizon of gamma = 0.995, so the crop-loss
    penalty alone cannot be credited to the decision; health starts falling ~2 days before
    death, while the damage is still reversible, which brings the signal inside the horizon.
    """

    def __init__(self, env, gamma: float, kappa: float = None):
        super().__init__(env)
        from hydroponics_env.objectives import CROP_LOSS_PENALTY
        self.gamma, self.kappa = gamma, CROP_LOSS_PENALTY if kappa is None else kappa

    def _phi(self):
        from hydroponics_env import dynamics as dyn
        return self.kappa * self.env.unwrapped.x[dyn.HEALTH]

    def reset(self, **kw):
        out = self.env.reset(**kw)
        self.phi = self._phi()
        return out

    def step(self, action):
        obs, r, te, tr, info = self.env.step(action)
        phi = 0.0 if te else self._phi()
        f = self.gamma * phi - self.phi
        self.phi = phi
        info["shaping"] = f
        return obs, r + f, te, tr, info


WRAPPERS = {"shield": SafetyShield, "residual": ResidualOverRules}


# ---- factory ------------------------------------------------------------------------------
def env_config(smoke: bool = False, dr_scale: float | None = None, base: EnvConfig | None = None) -> EnvConfig:
    cfg = base or EnvConfig()
    if smoke:
        cfg.sim.cycle_days = SMOKE_CYCLE_DAYS
    if dr_scale is not None:
        cfg.sim.randomization_scale = dr_scale
        cfg.sim.domain_randomization = dr_scale > 0
    return cfg


def make_env(arm, seed: int, smoke: bool = False, weights=None, split: str = "train", config: EnvConfig | None = None,
             shield: bool = True, inner=None, shaping: bool | None = None):
    """The env as ``arm`` sees it. ``split`` picks the weather years (train / val / test / hot).

    ``config`` overrides the rig (stress tests); the arm's DR scale applies on top for training,
    and DR-wide (scale 1) also randomises the rig size and the installed actuators.
    ``inner`` wraps the bare simulator before the shield (e.g. the RARL adversary).
    Learners get ``HealthShaping`` in training (``shaping`` defaults to: learner and split == "train").
    """
    w = DEFAULT_WEIGHTS if weights is None else weights
    dr = getattr(arm, "dr_scale", None) if split == "train" else None
    env = HydroponicsEnv(env_config(smoke, dr, config), seed=seed, weights=w, split=split)
    if dr is not None and dr >= 1.0:
        from .stress import WideRandomization
        env = WideRandomization(env, seed)
    if inner is not None:
        env = inner(env)
    if shaping is None:
        shaping = split == "train" and getattr(arm, "learns", False)
    if shaping:
        from .agents import hyper
        env = HealthShaping(env, hyper(arm)["gamma"])
    for name in arm.wrappers:
        if name == "shield":
            env = SafetyShield(env, enabled=shield)
        else:
            env = WRAPPERS[name](env)
    return env


def find_wrapper(env, cls):
    while isinstance(env, gym.Wrapper):
        if isinstance(env, cls):
            return env
        env = env.env
    return None
