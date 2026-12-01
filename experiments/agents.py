"""Build, warm-start and query the learning agents."""
from __future__ import annotations

import os

import numpy as np
import torch
from sb3_contrib import RecurrentPPO
from stable_baselines3 import PPO, SAC
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecNormalize

from controllers import RuleBased

from .envs import make_env

GAMMA = 0.995  # 35-day episodes: look ahead ~2 days at 15-min steps


def _sizes(arm, smoke):
    """(n_envs, n_steps, batch); tiny in smoke mode."""
    if smoke:
        return 2, 32, 32
    return (8, 512, 256) if arm.agent == "ppo" else (8, 256, 256)


def make_training_env(arm, seed, smoke, monitor_dir, weights=None):
    n_envs, _, _ = _sizes(arm, smoke)
    # HYDRO_SUBPROC=1 steps the envs in separate processes: same envs and seeds, only faster when the
    # run has spare cores (one task per machine). Results are statistically equivalent.
    cls = SubprocVecEnv if os.environ.get("HYDRO_SUBPROC") == "1" and not smoke else DummyVecEnv
    vec = make_vec_env(lambda: make_env(arm, seed, smoke, weights=weights, train=True), n_envs=n_envs,
                       seed=seed, monitor_dir=str(monitor_dir), vec_env_cls=cls)
    # Observations are already in [-1, 1]; only scale rewards for value learning
    return VecNormalize(vec, norm_obs=False, norm_reward=True, gamma=GAMMA)


def _device(arm):
    """Small MLP/LSTM nets are faster on CPU (SB3 issue #1245); graph encoders use a GPU if present."""
    return "auto" if arm.policy in ("graph", "graph_flat", "mig") else "cpu"


class HybridPPO(PPO):
    """PPO that collects rollouts on the CPU and runs the minibatch updates on the GPU.

    Small-batch inference (8 envs) is kernel-launch bound on a GPU, large-batch updates are
    compute bound on a CPU; the algorithm and its numbers are unchanged, only where they run.
    """

    def collect_rollouts(self, env, callback, rollout_buffer, n_rollout_steps):
        gpu = self.device
        self.policy.to("cpu")
        self.device = rollout_buffer.device = torch.device("cpu")
        try:
            return super().collect_rollouts(env, callback, rollout_buffer, n_rollout_steps)
        finally:
            self.policy.to(gpu)
            self.device = rollout_buffer.device = gpu


def build_model(arm, env, seed, smoke, tb_log=None):
    _, n_steps, batch = _sizes(arm, smoke)
    policy, policy_kwargs = "MlpPolicy", {}
    if arm.policy in ("graph", "graph_flat"):
        if arm.agent != "ppo":
            raise ValueError("graph policies are implemented for PPO")
        from .policies.graph import ActuatorGraphPolicy, RelationalGraphExtractor
        policy_kwargs.update(features_extractor_class=RelationalGraphExtractor,
                             features_extractor_kwargs=dict(arm.graph))
        if arm.policy == "graph":
            policy = ActuatorGraphPolicy           # actions read off actuator nodes
    elif arm.policy == "mig":
        if arm.agent != "ppo":
            raise ValueError("MIG policies are implemented for PPO")
        from .policies.mig import MIGExtractor, MIGPolicy
        g = dict(arm.graph)
        policy_kwargs.update(features_extractor_class=MIGExtractor, critic=g.pop("critic", "separate"),
                             features_extractor_kwargs=g)
        policy = MIGPolicy
    # small MLP/LSTM nets are faster on CPU (SB3 issue #1245); the graph extractor may use a GPU
    device = _device(arm)
    common = dict(seed=seed, verbose=0, tensorboard_log=tb_log, gamma=GAMMA, device=device)

    if arm.agent == "ppo":
        if policy == "MlpPolicy":
            policy_kwargs.setdefault("net_arch", dict(pi=[128, 128], vf=[128, 128]))
        algo = HybridPPO if (arm.policy == "mig" and torch.cuda.is_available()
                             and os.environ.get("HYDRO_HYBRID", "1") == "1") else PPO
        model = algo(policy, env, n_steps=n_steps, batch_size=batch, n_epochs=10, learning_rate=3e-4,
                    gae_lambda=0.95, ent_coef=0.01, clip_range=0.2, policy_kwargs=policy_kwargs,
                    **common, **arm.algo_kwargs)
    elif arm.agent == "rppo":
        policy_kwargs.update(lstm_hidden_size=128, net_arch=dict(pi=[64], vf=[64]))
        model = RecurrentPPO("MlpLstmPolicy", env, n_steps=n_steps, batch_size=batch, n_epochs=10,
                             learning_rate=3e-4, gae_lambda=0.95, ent_coef=0.01,
                             policy_kwargs=policy_kwargs, **common, **arm.algo_kwargs)
    elif arm.agent == "sac":
        model = SAC("MlpPolicy", env, buffer_size=2_000 if smoke else 300_000,
                    learning_starts=50 if smoke else 10_000, batch_size=64 if smoke else 256,
                    train_freq=1, gradient_steps=1, policy_kwargs=policy_kwargs, **common, **arm.algo_kwargs)
    else:
        raise ValueError(f"{arm.name} is not a learning agent")

    if "residual" in arm.wrappers:
        bias_toward_following_rules(model)
    return model


def bias_toward_following_rules(model, logit=2.0):
    """Residual agents start by mostly deferring to the rules (choice 0 of each 3-way action)."""
    head = model.policy.action_net
    if hasattr(head, "follow_bias"):          # shared actuator head (graph policy)
        head.follow_bias(logit)
        return
    with torch.no_grad():
        head.bias[0::3] += logit


def pretrain_bc(model, arm, seed, smoke, weights=None, episodes=None, epochs=None):
    """Clone the rule controller into the policy before RL (maximum likelihood)."""
    episodes = episodes or (1 if smoke else 8)
    epochs = epochs or (1 if smoke else 10)
    env = make_env(arm, seed + 10_000, smoke, weights=weights)
    obs_buf, act_buf = [], []
    for ep in range(episodes):
        ctrl = RuleBased()
        obs, _ = env.reset(seed=seed + 10_000 + ep)
        done = False
        while not done:
            a = ctrl.act(obs, len(obs_buf))
            obs_buf.append(obs)
            act_buf.append(a)
            obs, _, te, tr, _ = env.step(a)
            done = te or tr
    obs_t = torch.as_tensor(np.array(obs_buf), dtype=torch.float32, device=model.device)
    act_t = torch.as_tensor(np.array(act_buf), dtype=torch.float32, device=model.device)
    opt = torch.optim.Adam(model.policy.parameters(), lr=1e-3)
    losses = []
    for _ in range(epochs):
        perm = torch.randperm(len(obs_t))
        for i in range(0, len(perm), 256):
            b = perm[i:i + 256]
            _, log_prob, _ = model.policy.evaluate_actions(obs_t[b], act_t[b])
            loss = -log_prob.mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            losses.append(loss.item())
    return {"bc_samples": len(obs_t), "bc_final_nll": float(np.mean(losses[-10:]))}


class PolicyActor:
    """``act(obs, step)`` / ``reset()`` for one evaluation episode of a trained model."""

    def __init__(self, arm, model):
        self.model, self.recurrent = model, arm.agent == "rppo"
        self.reset()

    def reset(self):
        self.state, self.start = None, np.ones((1,), dtype=bool)

    def act(self, obs, step):
        if not self.recurrent:
            return self.model.predict(obs, deterministic=True)[0]
        a, self.state = self.model.predict(obs, state=self.state, episode_start=self.start, deterministic=True)
        self.start = np.zeros((1,), dtype=bool)
        return a


def load_model(arm, path, device=None):
    return {"ppo": PPO, "rppo": RecurrentPPO, "sac": SAC}[arm.agent].load(path, device=device or _device(arm))


def to_cpu_for_rollouts(arm, model):
    """Evaluation is batch-1 inference: for graph policies the CPU is faster than a GPU."""
    if arm.policy == "mig":
        model.policy.to("cpu")
        model.device = torch.device("cpu")
    return model
