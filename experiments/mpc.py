"""Stage 6 (optional): privileged CEM-MPC reference on the test scenarios.

Not a deployable controller: it plans on the simulator itself (perfect model,
true state, the realised weather as a perfect forecast). It shows how much of
the objective an on/off controller could reach on these scenarios, i.e. the
headroom above the learners.

Every ``REPLAN_STEPS`` (1 h) it plans the next ``HORIZON_STEPS`` (6 h) with the
cross-entropy method over per-actuator on-probabilities in 1-h blocks:
``ITERS`` iterations of ``SAMPLES`` sampled plans, keeping the ``ELITE`` best
(reward = the env's w* reward, crop loss included), then executes the first
block of the mean plan's most likely actions. Plans run from
``env.get_state()`` snapshots, so the real episode is never disturbed.
"""
from __future__ import annotations

import numpy as np

from hydroponics_env.sensors import N_ACT

from . import registry
from .evaluate import run_episode, scenarios, summarise
from .envs import make_env

HORIZON_STEPS, BLOCK, REPLAN_STEPS = 24, 4, 4
ITERS, SAMPLES, ELITE = 3, 32, 6


class CEMPlanner:
    def __init__(self, env, seed=0, smoke=False):
        self.env = env
        self.u = env.unwrapped
        self.rng = np.random.default_rng(seed)
        self.smoke = smoke
        self.reset()

    def reset(self):
        self.plan, self.k = None, 0

    def _rollout(self, actions):
        snap = self.u.get_state()
        total = 0.0
        for a in actions:
            _, r, te, tr, _ = self.u.step(a)
            total += r
            if te or tr:
                break
        self.u.set_state(snap)
        return total

    def _plan(self):
        n_blocks = HORIZON_STEPS // BLOCK
        p = np.full((n_blocks, N_ACT), 0.5)
        iters, samples = (1, 4) if self.smoke else (ITERS, SAMPLES)
        for _ in range(iters):
            plans = (self.rng.random((samples, n_blocks, N_ACT)) < p).astype(np.int8)
            scores = [self._rollout(np.repeat(pl, BLOCK, axis=0)) for pl in plans]
            elite = plans[np.argsort(scores)[-ELITE:]]
            p = 0.3 * p + 0.7 * elite.mean(0)
        return np.repeat((p > 0.5).astype(np.int8), BLOCK, axis=0)

    def act(self, obs, step):
        if self.plan is None or self.k >= REPLAN_STEPS:
            self.plan, self.k = self._plan(), 0
        a = self.plan[self.k]
        self.k += 1
        return a


def run_shard(shard, shards, smoke=False) -> dict:
    from .tasks import resolve_weights
    arm = registry.get("rules_default")
    w = resolve_weights(registry.SELECTED, smoke)
    todo = list(scenarios("smoke" if smoke else "test"))[shard - 1::shards]
    eps = []
    for year, doy, seed in todo:
        env = make_env(arm, seed, smoke, weights=w, split="test" if not smoke else "val")
        env.unwrapped.years = (year,)
        c = CEMPlanner(env, seed, smoke)
        eps.append(run_episode(env, c.act, c.reset, year, doy, seed, w))
        print(f"  mpc {year}-{doy}: score {eps[-1]['score']:.3f}")
    return {"shard": shard, "shards": shards, "summary": summarise(eps, w)}
