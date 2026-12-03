"""Experiment-layer checks: wrappers, scenarios, versioning, graph structure, graph policies, statistics, batches."""
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
warnings.filterwarnings("ignore")

from experiments import batches, registry, stats, tasks, version  # noqa: E402
from experiments.envs import SHIELD_PENALTY, ResidualOverRules, find_wrapper, make_env  # noqa: E402
from experiments.evaluate import scenarios  # noqa: E402
from hydroponics_env.env import SPLITS  # noqa: E402
from hydroponics_env.sensors import N_ACT, OBS_DIM  # noqa: E402


def test_residual_sees_the_rules_proposal_and_follows_it():
    env = make_env(registry.get("mlp_residual"), 0, smoke=True)
    obs, _ = env.reset(seed=0)
    assert obs.shape == (OBS_DIM + N_ACT,)
    res = find_wrapper(env, ResidualOverRules)
    assert np.array_equal(obs[OBS_DIM:] > 0, res.base.astype(bool))
    _, _, _, _, info = env.step(np.zeros(N_ACT, dtype=int))           # follow the rules everywhere
    assert info["residual_overrides"] == 0


def test_shield_charges_a_penalty_and_interlocks():
    env = make_env(registry.get("ppo_mlp"), 0, smoke=True)
    env.reset(seed=0)
    a = np.zeros(N_ACT, dtype=int)
    a[0] = a[1] = 1                                                  # acid and base together
    a[6] = a[8] = 1                                                  # heater and cooler together
    _, r, _, _, info = env.step(a)
    assert info["blocks_ph_up"] == 1 and info["blocks_ph_down"] == 1 and info["blocks_cooler"] == 1
    assert info["shield_penalty"] == pytest.approx(SHIELD_PENALTY * info["shield_blocks"])
    assert info["act_cooler"] == 0


def test_scenarios_are_chronological_and_inside_their_years():
    for split in ("val", "test", "hot"):
        sc = scenarios(split)
        assert {y for y, _, _ in sc} == set(SPLITS[split])
        assert len({s for _, _, s in sc}) == len(sc)
    assert 20 <= len(scenarios("val")) <= 26 and 44 <= len(scenarios("test")) <= 50
    assert {y for y, _, _ in scenarios("tune")} <= set(SPLITS["train"])
    seeds = [{s for _, _, s in scenarios(k)} for k in ("tune", "train", "val", "test", "hot")]
    assert sum(len(s) for s in seeds) == len(set().union(*seeds))


def test_version_record_detects_changes(tmp_path, monkeypatch):
    rec = version.record()
    assert version.compatible(rec)[0]
    bad = json.loads(json.dumps(rec))
    bad["core"]["hash"] = "000000000000"
    assert not version.compatible(bad)[0]
    bad = json.loads(json.dumps(rec))
    bad["frozen"]["scale.json"] = "deadbeef0000"
    assert not version.compatible(bad)[0]


def test_graph_sources_and_degree_preserving_rewiring():
    from experiments.policies import graph_structure as gs
    E = gs.edges("mechanism")
    gs.validate(E)
    assert len(E) == 41 and all(any(e["src"] == gs.ACT_NODE[a] for e in E) for a in gs.ACTUATOR_NAMES)
    R = gs.edges("mechanism", seed=3, rewire=True)
    gs.validate(R)
    A, B = gs.adjacency(E), gs.adjacency(R)
    assert (A.sum(0) == B.sum(0)).all() and (A.sum(1) == B.sum(1)).all() and (A != B).any()
    assert gs.edges("mechanism", seed=4, rewire=True) != R                       # a new graph per seed
    assert len(gs.edges("complete")) == gs.N_NODES * (gs.N_NODES - 1) and gs.edges("self") == []
    allowed, code = gs.mask_and_direction(E)
    assert allowed.diagonal().all() and (allowed == allowed.T).all()
    h, a = gs.NODE_INDEX["air_temp"], gs.NODE_INDEX["a_heater"]
    assert code[h, a] == gs.CAUSE_TO_EFFECT and code[a, h] == gs.EFFECT_TO_CAUSE


def _grad_outside_reach(policy, source, obs_dim, layers=2):
    import torch
    from experiments.policies import graph_structure as gs
    cols = gs.feature_columns(obs_dim)
    R = gs.reach(gs.edges(source), layers)
    x = torch.zeros(1, obs_dim, requires_grad=True)
    worst = 0.0
    for k, node in enumerate(gs.ACTUATOR_NODES):
        logits = policy.action_net(policy.mlp_extractor.forward_actor(policy.extract_features(x)))
        g, = torch.autograd.grad(logits[0, 3 * k:3 * k + 3].sum(), x)
        outside = [c for j in range(gs.N_NODES) if not R[node, j] for c in cols[j]]
        worst = max(worst, float(g[0, outside].abs().max()) if outside else 0.0)
    return worst


def test_mig_parameters_are_graph_independent_and_mask_is_exact():
    from gymnasium.spaces import Box, MultiDiscrete
    from experiments.policies.masked_mlp import MaskedMLPPolicy
    from experiments.policies.gat import GATPolicy, actor_parameters
    obs_space, act = Box(-1, 1, (OBS_DIM + N_ACT,)), MultiDiscrete([3] * N_ACT)
    lr = lambda _: 3e-4  # noqa: E731
    counts = {actor_parameters(GATPolicy(obs_space, act, lr, features_extractor_kwargs=g))
              for g in ({"source": "mechanism"}, {"source": "complete"}, {"source": "mechanism", "rewire": True,
                                                                      "graph_seed": 2})}
    assert len(counts) == 1                                                   # only the mask differs
    gat = GATPolicy(obs_space, act, lr, features_extractor_kwargs={"source": "mechanism"})
    assert _grad_outside_reach(gat, "mechanism", OBS_DIM + N_ACT) == 0.0          # structural guarantee
    mm = MaskedMLPPolicy(obs_space, act, lr, features_extractor_kwargs={"source": "mechanism"})
    assert _grad_outside_reach(mm, "mechanism", OBS_DIM + N_ACT) == 0.0          # same dependency structure
    assert abs(actor_parameters(mm) / counts.pop() - 1) < 0.05                 # width-matched
    noprop = GATPolicy(obs_space, act, lr, features_extractor_kwargs={"source": "mechanism", "proposal": False})
    assert int(noprop.features_extractor.gather.max()) == OBS_DIM + N_ACT      # proposal columns never read


def test_unavailable_actuators_are_masked_in_the_logits():
    import torch
    from gymnasium.spaces import Box, MultiBinary, MultiDiscrete
    from experiments.policies import graph_structure as gs
    from experiments.policies.masking import MaskedMlpPolicy
    from experiments.policies.gat import GATPolicy
    lr = lambda _: 3e-4  # noqa: E731
    av = gs.availability_columns()
    p = GATPolicy(Box(-1, 1, (OBS_DIM + N_ACT,)), MultiDiscrete([3] * N_ACT), lr,
                  features_extractor_kwargs={"source": "complete"})
    o = torch.ones(1, OBS_DIM + N_ACT)
    o[0, av[3]] = -1
    probs = p.get_distribution(o).distribution[3].probs[0]
    assert float(probs[1]) == pytest.approx(1.0) and torch.isfinite(p.get_distribution(o).entropy()).all()
    b = MaskedMlpPolicy(Box(-1, 1, (OBS_DIM,)), MultiBinary(N_ACT), lr)
    o = torch.ones(1, OBS_DIM)
    o[0, av[2]] = -1
    assert float(b.get_distribution(o).distribution.probs[0, 2]) == 0.0


def test_float_valve_forces_top_up_on_the_true_level():
    from hydroponics_env import EnvConfig, HydroponicsEnv
    from hydroponics_env import dynamics as dyn
    env = HydroponicsEnv(EnvConfig(), seed=0, split="train")
    env.reset(seed=0)
    env.x[dyn.VOL] = 0.3 * env.cfg.reservoir.capacity_L
    *_, info = env.step(np.zeros(N_ACT, dtype=int))
    assert info["float_valve"] == 1 and info["act_water_up"] == 1
    env.x[dyn.VOL] = 0.8 * env.cfg.reservoir.capacity_L
    *_, info = env.step(np.zeros(N_ACT, dtype=int))
    assert info["float_valve"] == 0 and info["act_water_up"] == 0


def test_direct_effect_replay_is_exact_without_perturbation():
    from experiments import graph_sources as graphs
    ep = graphs._episode(0, 0, "rules")
    zero = {k: 0.0 for k in graphs._ranges([ep])}
    p = graphs._Point(ep, 400, zero)
    nom = p.nominal_obs()
    for src, tgt in (("air_temp", "humidity"), ("reservoir", "water_temp"), ("plant", "ph"), ("weather", "air_temp")):
        po = p.partial(src, tgt)
        # equal up to the pH solver's warm start (rounding level)
        assert all(abs(a - b) <= 1e-9 * max(1.0, abs(b)) for h in graphs.MEASURE for a, b in zip(po[h], nom[h][tgt]))


def test_stats():
    a = {0: [1.0, 2.0, 3.0, 4.0], 1: [1.1, 2.1, 3.1, 4.1]}
    b = {0: [0.5, 1.5, 2.5, 3.5], 1: [0.4, 1.4, 2.4, 3.4]}
    d = stats.paired_diff_ci(a, b, n_boot=500)
    assert d["diff_iqm"] == pytest.approx(0.6, abs=1e-9) and d["ci_lo"] > 0
    assert stats.prob_improvement(a, b, n_boot=200)["poi"] > 0.5
    h = stats.holm({"c1": 0.01, "c2": 0.04, "c3": 0.03})
    assert h["c1"] == pytest.approx(0.03) and h["c2"] >= h["c3"]


def test_every_batch_task_has_a_folder_and_parts_exist():
    parts = json.loads(batches.PARTS.read_text(encoding="utf-8"))
    for name, fn in batches.BATCHES.items():
        ts = fn()
        assert ts, name
        assert len({str(tasks.out_dir(t)) for t in ts}) == len(ts), name
        assert sum(len(v) for k, v in parts[name].items() if not k.startswith("_")) == len(ts), name


def test_registry_arms():
    tiers = {t: [a.name for a in registry.ARMS if a.tier == t] for t in "ABCR"}
    assert tiers["A"] == ["mlp_residual", "gat_mechanism", "gat_complete", "gat_rewired_mechanism"]
    assert all(len(registry.get(n).seeds) == len(registry.SEEDS_A) for n in tiers["A"])
    assert len(tiers["B"]) == 10 and len(tiers["C"]) == 4 and len(tiers["R"]) == 4
    assert len(registry.select(stage="s2")) == len(registry.LEARNER_TEMPLATES) * 4
    assert {registry.get(n).learner for n in tiers["A"] + tiers["B"]} <= set(registry.LEARNER_TEMPLATES)


def test_power_analysis():
    assert tasks._seeds_needed(0.03, 0.05) == 8
    assert tasks._mde(0.03, 8) <= 0.05


def test_train_task_smoke(tmp_path, monkeypatch):
    monkeypatch.setattr(tasks, "SMOKE_RESULTS", tmp_path)
    rec = tasks.run({"verb": "train", "args": {"arm": "gat_rewired_mechanism", "seed": 1}}, smoke=True, force=True)
    assert rec["best_steps"] in [c["steps"] for c in rec["curve"]]
    assert (tmp_path / "s3" / "gat_rewired_mechanism" / "seed_1" / "model_best.zip").exists()
    assert version.compatible(rec["version"])[0]


def test_health_shaping_is_training_only_and_telescopes():
    from experiments.envs import HealthShaping
    arm = registry.get("mlp_residual")
    env = make_env(arm, 0, smoke=True, split="train")
    sh = find_wrapper(env, HealthShaping)
    assert sh is not None and find_wrapper(make_env(arm, 0, smoke=True, split="val"), HealthShaping) is None
    env.reset(seed=0)
    phi0, total, disc = sh.phi, 0.0, 1.0
    for _ in range(20):
        *_, info = env.step(np.zeros(N_ACT, dtype=int))
        total += disc * info["shaping"]
        disc *= sh.gamma
    # discounted sum of F telescopes to gamma^n Phi(s_n) - Phi(s_0)
    assert total == pytest.approx(disc * sh.phi - phi0, abs=1e-9)
