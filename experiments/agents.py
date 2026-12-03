"""Build and query the learning agents (one training protocol for every learner).

PPO settings shared by all learners: 8 envs x 512 steps, 10 epochs, minibatch
256, GAE 0.95, clip 0.2, entropy 0.01, linear learning-rate anneal to zero and
target-KL early stopping (0.02) for stability. gamma and the initial learning
rate come from the Stage-2 grid (``registry.hyper``) or the tuning arm itself.
The critic is always an MLP 128x128 on the raw observation (structured policies included).
Every learner masks the logits of unavailable actuators (``policies.masking``).
"""
from __future__ import annotations

import os

import torch
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecNormalize

from . import registry
from .envs import make_env

DEFAULT_GAMMA = 0.995
DEFAULT_LR = 3e-4
TARGET_KL = 0.02


def _sizes(arm, smoke):
    """(n_envs, n_steps, batch); tiny in smoke mode."""
    if smoke:
        return 2, 32, 32
    return (8, 512, 256) if arm.agent == "ppo" else (8, 256, 256)


def hyper(arm) -> dict:
    h = {"gamma": DEFAULT_GAMMA, "learning_rate": DEFAULT_LR}
    h.update(registry.hyper(arm))
    h.update({k: v for k, v in arm.algo_kwargs.items() if k in ("gamma", "learning_rate")})
    return h


def make_training_env(arm, seed, smoke, monitor_dir, weights=None, env_fn=None):
    n_envs, _, _ = _sizes(arm, smoke)
    # HYDRO_SUBPROC=1 steps the envs in separate processes (same envs and seeds, only faster).
    cls = SubprocVecEnv if os.environ.get("HYDRO_SUBPROC") == "1" and not smoke else DummyVecEnv
    fn = env_fn or (lambda: make_env(arm, seed, smoke, weights=weights, split="train"))
    vec = make_vec_env(fn, n_envs=n_envs, seed=seed, monitor_dir=str(monitor_dir), vec_env_cls=cls)
    # observations are already in [-1, 1]; only scale rewards for value learning
    return VecNormalize(vec, norm_obs=False, norm_reward=True, gamma=hyper(arm)["gamma"])


def _device(arm):
    """Small MLP nets are faster on CPU (SB3 issue #1245); the attention policy may use a GPU."""
    return "auto" if arm.policy == "gat" else "cpu"


class HybridPPO(PPO):
    """PPO that collects rollouts on the CPU and runs the minibatch updates on the GPU (same numbers)."""

    def collect_rollouts(self, env, callback, rollout_buffer, n_rollout_steps):
        gpu = self.device
        self.policy.to("cpu")
        self.device = rollout_buffer.device = torch.device("cpu")
        try:
            return super().collect_rollouts(env, callback, rollout_buffer, n_rollout_steps)
        finally:
            self.policy.to(gpu)
            self.device = rollout_buffer.device = gpu


def linear(lr0):
    return lambda progress: lr0 * progress            # progress: 1 -> 0 over training


def build_model(arm, env, seed, smoke, tb_log=None):
    _, n_steps, batch = _sizes(arm, smoke)
    h = hyper(arm)
    from .policies.masking import MaskedMlpPolicy
    policy, policy_kwargs = MaskedMlpPolicy, {}
    if arm.policy in ("gat", "mmlp"):
        g = dict(arm.graph)
        if arm.policy == "gat":
            from .policies.gat import GATExtractor as fx_cls, GATPolicy as policy
        else:
            from .policies.masked_mlp import MaskedMLPExtractor as fx_cls, MaskedMLPPolicy as policy
        policy_kwargs.update(features_extractor_class=fx_cls, features_extractor_kwargs={**g, "graph_seed": seed})
    device = _device(arm)
    common = dict(seed=seed, verbose=0, tensorboard_log=tb_log, gamma=h["gamma"], device=device,
                  learning_rate=linear(h["learning_rate"]), target_kl=TARGET_KL)
    extra = {k: v for k, v in arm.algo_kwargs.items() if k not in ("gamma", "learning_rate")}
    if arm.agent == "ppo":
        if arm.policy == "mlp":
            policy_kwargs.setdefault("net_arch", dict(pi=list(arm.net_arch), vf=[128, 128]))
        algo = HybridPPO if (arm.policy == "gat" and torch.cuda.is_available()
                             and os.environ.get("HYDRO_HYBRID", "1") == "1") else PPO
        model = algo(policy, env, n_steps=n_steps, batch_size=batch, n_epochs=10, gae_lambda=0.95,
                     ent_coef=0.01, clip_range=0.2, policy_kwargs=policy_kwargs, **common, **extra)
    else:
        raise ValueError(f"{arm.name} is not a learning agent")
    if arm.residual:
        bias_toward_following_rules(model)
    return model


def bias_toward_following_rules(model, logit=2.0):
    """Residual agents start by mostly deferring to the rules (choice 0 of each 3-way action)."""
    head = model.policy.action_net
    if hasattr(head, "follow_bias"):
        head.follow_bias(logit)
        return
    with torch.no_grad():
        head.bias[0::3] += logit


class PolicyActor:
    """``act(obs, step)`` / ``reset()`` for one evaluation episode of a trained model."""

    def __init__(self, arm, model):
        self.model = model

    def reset(self):
        pass

    def act(self, obs, step):
        return self.model.predict(obs, deterministic=True)[0]


def load_model(arm, path, device="cpu"):
    return PPO.load(path, device=device)


def to_cpu(model):
    """Evaluation is batch-1 inference: the CPU is faster than a GPU."""
    model.policy.to("cpu")
    model.device = torch.device("cpu")
    return model


def count_parameters(model) -> dict:
    p = model.policy
    if hasattr(p.action_net, "act_idx"):
        from .policies.gat import actor_parameters
        actor = actor_parameters(p)
    else:
        actor = sum(x.numel() for x in p.mlp_extractor.policy_net.parameters()) + \
            sum(x.numel() for x in p.action_net.parameters())
    return {"actor": int(actor), "total": int(sum(x.numel() for x in p.parameters()))}
