"""Robust adversarial RL (RARL; Pinto et al. 2017) on the simulator's disturbance channel.

The adversary is a PPO agent that, every step, sets the disturbance channel
within a fixed budget (in rig-normalised units, scaled with the floor area):

  heat        +-25 W per m2 of floor (a door left open, a heat wave, a hot lamp)
  moisture    +-3e-6 kg/s per m2 (a leak, wet floor, a dripping pad)
  leak        0 .. 0.5 air changes per hour of extra infiltration (a torn film)
  uptake      x0.8 .. x1.2 nutrient/alkalinity uptake (root health)

Its reward is minus the protagonist's. Training alternates: the protagonist
learns for ``PHASE`` steps against the frozen (stochastic) adversary, then the
adversary learns for ``PHASE`` steps against the frozen protagonist; both get
the same number of environment steps. Wide domain randomisation stays on.
"""
from __future__ import annotations

import gymnasium as gym
import numpy as np
from gymnasium.spaces import Box
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from .envs import make_env

PHASE = 50_000
HEAT_W_M2, MOIST_KG_S_M2, LEAK_ACH, UPTAKE = 25.0, 3e-6, 0.5, 0.2


def disturbance(env, a) -> dict:
    u = env.unwrapped
    cfg = u.cfg if hasattr(u, "cfg") else u.base_config
    a = np.clip(np.asarray(a, dtype=float), -1.0, 1.0)
    area = cfg.greenhouse.floor_area_m2
    return {"heat_W": a[0] * HEAT_W_M2 * area, "moisture_kg_s": a[1] * MOIST_KG_S_M2 * area,
            "leak_m3_s": (a[2] + 1.0) / 2.0 * LEAK_ACH * cfg.greenhouse.volume_m3 / 3600.0,
            "uptake_mult": 1.0 + a[3] * UPTAKE}


class AdversaryHook(gym.Wrapper):
    """Innermost wrapper: applies the adversary's action (from ``holder['adversary']``) every step."""

    def __init__(self, env, holder):
        super().__init__(env)
        self.holder = holder
        self.external = None              # set by AdversaryEnv when the adversary itself is learning

    def reset(self, **kw):
        obs, info = self.env.reset(**kw)
        self.last_obs = obs
        return obs, info

    def step(self, action):
        if self.external is not None:
            a = self.external
        elif self.holder.get("adversary") is not None:
            a = self.holder["adversary"].predict(self.last_obs, deterministic=False)[0]
        else:
            a = np.zeros(4)
        self.env.unwrapped.set_disturbance(**disturbance(self.env, a))
        obs, r, te, tr, info = self.env.step(action)
        self.last_obs = obs
        return obs, r, te, tr, info


class AdversaryEnv(gym.Env):
    """The adversary's view: the protagonist (frozen, stochastic) acts inside; reward = -protagonist reward."""

    def __init__(self, arm, seed, smoke, weights, holder):
        self.holder = holder
        self.hooks = []

        def inner(e):
            h = AdversaryHook(e, holder)
            self.hooks.append(h)
            return h
        self.env = make_env(arm, seed, smoke, weights=weights, split="train", inner=inner)
        self.hook = self.hooks[0]
        self.observation_space = self.hook.observation_space
        self.action_space = Box(-1.0, 1.0, shape=(4,), dtype=np.float32)

    def reset(self, seed=None, options=None):
        self.p_obs, info = self.env.reset(seed=seed, options=options)
        return self.hook.last_obs, info

    def step(self, action):
        self.hook.external = np.asarray(action)
        pa = self.holder["protagonist"].predict(self.p_obs, deterministic=False)[0]
        self.p_obs, r, te, tr, info = self.env.step(pa)
        self.hook.external = None
        return self.hook.last_obs, -r, te, tr, info


def train_rarl(arm, seed, steps, weights, out, smoke, marks):
    from .agents import build_model, hyper
    from .tasks import _checkpoint_callback
    holder = {"adversary": None, "protagonist": None}
    n_envs = 2 if smoke else 8
    gamma = hyper(arm)["gamma"]
    p_vec = make_vec_env(lambda: make_env(arm, seed, smoke, weights=weights, split="train",
                                          inner=lambda e: AdversaryHook(e, holder)),
                         n_envs=n_envs, seed=seed, monitor_dir=str(out / "monitor"), vec_env_cls=DummyVecEnv)
    p_env = VecNormalize(p_vec, norm_obs=False, norm_reward=True, gamma=gamma)
    protagonist = build_model(arm, p_env, seed, smoke)
    holder["protagonist"] = protagonist
    a_vec = make_vec_env(lambda: AdversaryEnv(arm, seed + 50_000, smoke, weights, holder), n_envs=n_envs,
                         seed=seed + 50_000, vec_env_cls=DummyVecEnv)
    a_env = VecNormalize(a_vec, norm_obs=False, norm_reward=True, gamma=gamma)
    adversary = PPO("MlpPolicy", a_env, n_steps=32 if smoke else 512, batch_size=32 if smoke else 256,
                    learning_rate=3e-4, gamma=gamma, ent_coef=0.01, seed=seed, device="cpu", verbose=0,
                    policy_kwargs={"net_arch": dict(pi=[64, 64], vf=[64, 64])})
    phase = max(64, steps // 4) if smoke else PHASE
    cb = _checkpoint_callback(marks, out / "ckpt")
    done = 0
    history = []
    while done < steps:
        n = min(phase, steps - done)
        holder["adversary"] = adversary
        protagonist.learn(total_timesteps=n, reset_num_timesteps=False, callback=cb, progress_bar=False)
        holder["adversary"] = None
        adversary.learn(total_timesteps=n, reset_num_timesteps=False, progress_bar=False)
        done += n
        history.append({"steps": done})
    holder["adversary"] = None
    adversary.save(str(out / "adversary"))
    p_env.close()
    a_env.close()
    return protagonist, {"rarl_phases": len(history), "rarl_phase_steps": phase,
                         "adversary_budget": {"heat_W_per_m2": HEAT_W_M2, "moisture_kg_s_per_m2": MOIST_KG_S_M2,
                                              "leak_ach": LEAK_ACH, "uptake_rel": UPTAKE}}
