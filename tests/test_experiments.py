"""Experiment-suite checks (fast, no long training)."""
import sys
import warnings
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
warnings.filterwarnings("ignore", message=".*SYNTHETIC.*")

from experiments import distribute, pareto, registry  # noqa: E402
from experiments.envs import TrendFeatures, make_env  # noqa: E402
from experiments.policies.graph import CAUSAL_EDGES, N_NODES, NODE_INDEX, adjacency  # noqa: E402
from experiments.preference import EVAL_PREFERENCES  # noqa: E402
from hydroponics_env.sensors import OBS_DIM  # noqa: E402

TMP = Path("results/smoke/_test")


# ---- Pareto maths ------------------------------------------------------------------------
def test_non_dominated():
    P = np.array([[1, 1], [2, 0.5], [0.5, 0.5], [2, 1]])
    assert pareto.non_dominated(P).tolist() == [False, False, False, True]
    P = np.array([[1, 2], [2, 1], [0.5, 0.5]])
    assert pareto.non_dominated(P).tolist() == [True, True, False]


def test_hypervolume_hand_checked():
    ref = np.zeros(2)
    assert pareto.hypervolume(np.array([[1.0, 1.0]]), ref) == pytest.approx(1.0)
    # two boxes 2x1 and 1x2 overlapping in a 1x1 square: 2 + 2 - 1
    assert pareto.hypervolume(np.array([[2.0, 1.0], [1.0, 2.0]]), ref) == pytest.approx(3.0)
    # 3-D: unit cube plus a 2x0.5x0.5 slab sharing 1x0.5x0.5 -> 1 + 0.5 - 0.25
    P = np.array([[1.0, 1.0, 1.0], [2.0, 0.5, 0.5]])
    assert pareto.hypervolume(P, np.zeros(3)) == pytest.approx(1.25)
    # dominated points and points below the reference add nothing
    assert pareto.hypervolume(np.array([[1.0, 1.0], [0.5, 0.5], [-1, 3]]), ref) == pytest.approx(1.0)


def _o(y, q, e, r):
    return {"yield_g": y, "quality": q, "energy_kwh": e, "resource_units": r}


def test_operating_point_is_quality_first():
    base = _o(200, 0.80, 10, 50)
    pts = [
        {"feasible": True, "objectives": _o(400, 0.60, 5, 20)},     # big but fails the quality floor
        {"feasible": True, "objectives": _o(210, 0.95, 8, 45)},     # beats the baseline everywhere
        {"feasible": True, "objectives": _o(150, 0.96, 2, 5)},      # higher gain but less yield than baseline
        {"feasible": False, "objectives": _o(500, 0.99, 1, 1)},     # lost a crop
    ]
    idx, reason = pareto.select_operating_point(pts, q_floor=0.9, baseline=base)
    assert idx == 1 and "beat the default rules" in reason
    idx, _ = pareto.select_operating_point(pts, q_floor=0.9)          # no baseline: largest mean gain
    assert idx == 2


# ---- preference conditioning ----------------------------------------------------------------
def test_preferences_are_valid_simplex_points():
    assert len(EVAL_PREFERENCES) == 15
    for w in EVAL_PREFERENCES:
        assert np.all(w >= 0) and w.sum() == pytest.approx(1.0)


def test_front_arms_cover_every_preference():
    arms = registry.FRONT_ARMS
    assert len(arms) == len(EVAL_PREFERENCES)
    for arm, w in zip(arms, EVAL_PREFERENCES):
        assert arm.stage == "reward" and np.allclose(arm.weights, w)
    assert registry.expand(["front", "rules_grid"]) == [a.name for a in arms] + ["rules_grid"]


def test_front_env_rewards_its_own_preference():
    arm = registry.FRONT_ARMS[11]
    env = make_env(arm, seed=0, smoke=True, weights=arm.weights)
    env.reset(seed=0)
    from hydroponics_env.objectives import scalarise
    _, r, _, _, info = env.step(np.zeros(9, dtype=int))
    assert r == pytest.approx(scalarise(info["objectives"], np.array(arm.weights)))


# ---- wrappers and policies --------------------------------------------------------------------
def test_shield_blocks_simultaneous_ph_dosing_and_high_ec():
    env = make_env(registry.get("ppo_mlp"), seed=0, smoke=True)
    env.reset(seed=0)
    *_, info = env.step(np.array([1, 1, 0, 0, 0, 0, 0, 0, 0]))
    assert info["act_ph_up"] == 0 and info["act_ph_down"] == 0 and info["shield_blocks"] == 2
    env.unwrapped.x[6] = 3.0 * env.unwrapped.x[5]   # EC = 3.0
    env.step(np.zeros(9))
    *_, info = env.step(np.array([0, 0, 1, 0, 0, 0, 0, 0, 0]))
    assert info["act_ec_up"] == 0


def test_residual_follow_reproduces_rules():
    from controllers import RuleBased
    from experiments.envs import env_config
    from hydroponics_env import HydroponicsEnv
    a = make_env(registry.get("mlp_residual"), seed=0, smoke=True, train=False)
    b = HydroponicsEnv(env_config(True), seed=0)
    oa, _ = a.reset(seed=0, options={"start_doy": 15})
    ob, _ = b.reset(seed=0, options={"start_doy": 15})
    rules = RuleBased()
    for n in range(20):
        oa, *_ = a.step(np.zeros(9, dtype=int))
        ob, *_ = b.step(rules.act(ob, n))
        assert np.allclose(oa, ob)


def test_graph_relations_and_head():
    from experiments.agents import build_model, make_training_env
    from experiments.policies.graph import RelationalAttention
    A = adjacency("causal")
    assert int(A.sum()) == len(CAUSAL_EDGES) and int(adjacency("random", 1).sum()) == len(CAUSAL_EDGES)
    h = torch.randn(1, N_NODES, 8)
    heater = NODE_INDEX["a_heater"]
    assert RelationalAttention(8, A)(h)[0, heater].abs().sum() == 0                # nothing causes an actuator
    assert RelationalAttention(8, A.T.contiguous())(h)[0, heater].abs().sum() > 0  # it hears its effects
    for name, n_logits in (("graph", 9), ("graph_residual", 27)):
        arm = registry.get(name)
        env = make_training_env(arm, 0, smoke=True, monitor_dir=TMP, weights=[0.25] * 4)
        model = build_model(arm, env, 0, smoke=True)
        obs = torch.as_tensor(env.reset(), dtype=torch.float32, device=model.device)
        assert model.policy.action_net(model.policy.extract_features(obs)).shape == (obs.shape[0], n_logits)


def test_residual_policy_starts_by_following_rules():
    from experiments.agents import build_model, make_training_env
    arm = registry.get("mlp_residual")
    env = make_training_env(arm, 0, smoke=True, monitor_dir=TMP, weights=[0.25] * 4)
    model = build_model(arm, env, 0, smoke=True)
    action, _ = model.predict(env.reset(), deterministic=True)
    assert (action == 0).all()


def test_trend_features_flat_when_constant():
    env = TrendFeatures(make_env(registry.get("do_nothing"), seed=0, smoke=True))
    obs, _ = env.reset(seed=0)
    from hydroponics_env.sensors import SENSOR_NAMES
    assert obs.shape[0] == OBS_DIM + len(SENSOR_NAMES) and np.allclose(obs[OBS_DIM:], 0.0)


# ---- registry and distribution -------------------------------------------------------------------
def test_benchmark_arms_use_selected_reward():
    for arm in registry.select(stage="benchmark"):
        assert arm.needs_selected or arm.controller in ("do_nothing", "rule_based", "privileged")


def test_assignment_balances_load():
    tasks = distribute.build_tasks(registry.select(stage="benchmark"))
    tasks, load = distribute.assign(tasks, ["a", "b", "c"])
    assert all("assignee" in t for t in tasks)
    assert max(load.values()) - min(load.values()) <= max(t["est_hours"] for t in tasks)
    assert sum(len(distribute.shard(tasks, i, 3)) for i in (1, 2, 3)) == len(tasks)


def test_operating_point_relaxes_when_nothing_is_feasible():
    o = _o(200, 0.9, 10, 50)
    pts = [{"feasible": False, "survival": 0.9, "objectives": o},
           {"feasible": False, "survival": 0.95, "objectives": {**o, "yield_g": 150}}]
    idx, reason = pareto.select_operating_point(pts, q_floor=0.5)
    assert idx == 1 and "relaxed" in reason
