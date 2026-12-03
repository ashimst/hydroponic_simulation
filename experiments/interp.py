"""Interpretability metrics for residual policies (pre-registered secondary metrics).

Mechanism specificity
    For each actuator a, integrated gradients (baseline = the mean validation
    observation, 32 steps) of the summed residual logits of a, over observations
    visited on the validation scenarios. share_a(S) = attribution mass on the
    observation entries S / total mass. specificity_a = share_a(M_a) - mean over
    b != a of share_a(M_b), where M_a is a's mechanism set from the Jacobian graph
    (``graph_structure.mechanism_sets``). Chance level: the same statistic under
    uniform attribution (|M_a|/D - mean |M_b|/D), reported per actuator.
    CIs by bootstrap over observations.

Counterfactual sign tests
    Physically required directions of the residual's force-on probability, checked
    on visited states with a one-entry perturbation of the observation:
      heater:   temperature -2 K       -> P(force heater on) must not fall
      cooler:   temperature +2 K       -> P(force cooler on) must not fall
      fans:     humidity +10 %RH       -> P(force exhaust on) must not fall
      ph_down:  pH +0.3                -> P(force pH-down on) must not fall
      ec_up:    EC -0.3                -> P(force EC-up on) must not fall
      water_up: volume -10 % of capacity -> P(force top-up on) must not fall
    Reported as the fraction of states where the direction holds.
"""
from __future__ import annotations

import numpy as np
import torch

from hydroponics_env.sensors import ACTUATOR_NAMES, ALL_SCALES, IDX, N_ACT, OBS_NAMES

from .policies import graph_structure as gs

SIGN_TESTS = [("heater", "temperature", -2.0), ("cooler", "temperature", +2.0),
              ("exhaust_fan", "humidity", +10.0), ("ph_down", "pH", +0.3), ("ec_up", "EC", -0.3),
              ("water_up", "volume", -0.1)]


def _logits(model, obs_t):
    dist = model.policy.get_distribution(obs_t)
    return torch.stack([d.logits for d in dist.distribution], dim=1)        # [B, N_ACT, 3]


def integrated_gradients(model, obs, baseline, steps=32):
    """[B, N_ACT, D] attributions of each actuator's summed residual logits (force-off + force-on)."""
    x = torch.as_tensor(obs, dtype=torch.float32)
    b = torch.as_tensor(baseline, dtype=torch.float32).expand_as(x)
    total = torch.zeros(x.shape[0], N_ACT, x.shape[1])
    for k in range(1, steps + 1):
        xi = (b + (k / steps) * (x - b)).requires_grad_(True)
        lg = _logits(model, xi)
        for a in range(N_ACT):
            g, = torch.autograd.grad((lg[:, a, 1] + lg[:, a, 2]).sum(), xi, retain_graph=True)
            total[:, a] += g
    return (total / steps * (x - b).unsqueeze(1)).detach().numpy()


def specificity(attr, n_boot=1000, seed=0) -> dict:
    sets = gs.mechanism_sets()
    D = attr.shape[2]
    names = OBS_NAMES + [f"proposed_{a}" for a in ACTUATOR_NAMES][:max(0, D - len(OBS_NAMES))]
    col = {n: i for i, n in enumerate(names)}
    masks = {a: np.isin(np.arange(D), [col[f] for f in sets[a] if f in col]) for a in ACTUATOR_NAMES}
    rng = np.random.default_rng(seed)
    out = {}
    for i, a in enumerate(ACTUATOR_NAMES):
        mass = np.abs(attr[:, i, :])
        share = lambda m, idx: (m[idx][:, masks[a]].sum() / max(m[idx].sum(), 1e-12),  # noqa: E731
                                np.mean([m[idx][:, masks[b]].sum() / max(m[idx].sum(), 1e-12)
                                         for b in ACTUATOR_NAMES if b != a]))
        allidx = np.arange(len(mass))
        own, other = share(mass, allidx)
        boots = []
        for _ in range(n_boot):
            idx = rng.integers(0, len(mass), len(mass))
            o, t = share(mass, idx)
            boots.append(o - t)
        chance = masks[a].mean() - np.mean([masks[b].mean() for b in ACTUATOR_NAMES if b != a])
        out[a] = {"own_share": float(own), "other_share": float(other), "specificity": float(own - other),
                  "ci_lo": float(np.quantile(boots, 0.025)), "ci_hi": float(np.quantile(boots, 0.975)),
                  "chance": float(chance), "set_size": int(masks[a].sum())}
    return out


def sign_tests(model, obs, capacity_L=60.0) -> dict:
    x = torch.as_tensor(obs, dtype=torch.float32)
    with torch.no_grad():
        p0 = torch.softmax(_logits(model, x), -1)[:, :, 2]
    out = {}
    for act, entry, delta in SIGN_TESTS:
        y = x.clone()
        j = IDX[entry]
        if entry == "volume":
            y[:, j] += 2.0 * delta                      # volume entry = 2 V/cap - 1
        else:
            y[:, j] += delta / ALL_SCALES[entry][1]
        y = y.clamp(-1, 1)
        with torch.no_grad():
            p1 = torch.softmax(_logits(model, y), -1)[:, :, 2]
        a = ACTUATOR_NAMES.index(act)
        out[f"{act}<-{entry}{delta:+g}"] = float((p1[:, a] >= p0[:, a] - 1e-4).float().mean())
    return out


def collect_observations(arm, model, weights, n_scenarios=6, every=8):
    """Observations visited by the policy on the first validation scenarios."""
    from .agents import PolicyActor
    from .envs import make_env
    from .evaluate import scenarios
    obs_list = []
    actor = PolicyActor(arm, model)
    for year, doy, seed in scenarios("val")[:n_scenarios]:
        env = make_env(arm, seed, weights=weights, split="val")
        env.unwrapped.years = (year,)
        obs, _ = env.reset(seed=seed, options={"year": year, "start_doy": doy})
        actor.reset()
        n = 0
        while True:
            if n % every == 0:
                obs_list.append(obs)
            obs, _, te, tr, _ = env.step(actor.act(obs, n))
            n += 1
            if te or tr:
                break
    return np.array(obs_list, dtype=np.float32)


def analyse(arm, model, weights, n_obs=512, seed=0) -> dict:
    obs = collect_observations(arm, model, weights)
    rng = np.random.default_rng(seed)
    sample = obs[rng.choice(len(obs), size=min(n_obs, len(obs)), replace=False)]
    attr = integrated_gradients(model, sample, obs.mean(0, keepdims=True))
    return {"specificity": specificity(attr), "sign_tests": sign_tests(model, sample), "n_obs": len(sample)}
