"""The study's work as batches of tasks, one batch per stage step, in run order.

Each batch's tasks are independent of each other; a batch may need the freezing
step(s) before it (``needs``). ``write_parts`` turns a batch into numbered
outsourcing parts (outsourcing/parts.json).
"""
from __future__ import annotations

import json
from pathlib import Path

from . import registry
from .preference import EVAL_PREFERENCES

ROOT = Path(__file__).resolve().parents[1]
PARTS = ROOT / "outsourcing" / "parts.json"
MORRIS_SHARDS = 20
MPC_SHARDS = 12


def _train(names, seeds=None):
    out = []
    for n in names:
        arm = registry.get(n)
        out += [{"verb": "train", "args": {"arm": n, "seed": s}} for s in (seeds or arm.seeds)]
    return out


def s0_checks():
    return [{"verb": "calibrate"}, {"verb": "identify"}, {"verb": "g0"}]


def s0_pilot():
    """Gate G1: one seed each of the MLP residual, GAT-mechanism, GAT-complete and pure PPO."""
    return _train([a.name for a in registry.select(stage="s0")])


def s0_morris():
    return [{"verb": "morris", "args": {"shard": i, "shards": MORRIS_SHARDS}} for i in range(1, MORRIS_SHARDS + 1)]


def s1_front():
    return ([{"verb": "front", "args": {"k": k}} for k in range(len(EVAL_PREFERENCES))]
            + [{"verb": "baseline", "args": {"arm": "rules_default"}}])


def s1_rules():
    return [{"verb": "tune_rules"}]


def s1_baselines():
    names = [a.name for a in registry.select(stage="s1") if a.name != "rules_default"]
    return [{"verb": "baseline", "args": {"arm": n}} for n in names]


def s2_tune():
    return _train([a.name for a in registry.select(stage="s2")])


def s3_main():
    """Tier A: the primary family (H1-H4)."""
    return _train([a.name for a in registry.select(stage="s3", tier="A")])


def s3_secondary():
    """Tier B: graph sources, masked MLP, capacity control, pure PPO (estimation only)."""
    return _train([a.name for a in registry.select(stage="s3", tier="B")])


def s3_ablate():
    """Tier C: ablations and robustness to w."""
    return _train([a.name for a in registry.select(stage="s3", tier="C")])


def s4_stress():
    from .stress import FAMILIES, STRESS_ARMS
    out = []
    for arm in STRESS_ARMS:
        a = registry.get(arm)
        seeds = a.seeds if a.learns else (0,)
        out += [{"verb": "stress", "args": {"arm": arm, "seed": s, "family": f}} for s in seeds for f in FAMILIES]
    return out


def s5_robust():
    return _train([a.name for a in registry.select(stage="s5")])


def s5_stress():
    from .stress import FAMILIES
    return [{"verb": "stress", "args": {"arm": a.name, "seed": s, "family": f}}
            for a in registry.select(stage="s5") for s in a.seeds for f in FAMILIES]


def s6_mpc():
    return [{"verb": "mpc", "args": {"shard": i, "shards": MPC_SHARDS}} for i in range(1, MPC_SHARDS + 1)]


BATCHES = {"s0_checks": s0_checks, "s0_pilot": s0_pilot, "s0_morris": s0_morris, "s1_front": s1_front,
           "s1_rules": s1_rules, "s1_baselines": s1_baselines, "s2_tune": s2_tune, "s3_main": s3_main,
           "s3_secondary": s3_secondary, "s3_ablate": s3_ablate, "s4_stress": s4_stress, "s5_robust": s5_robust, "s5_stress": s5_stress,
           "s6_mpc": s6_mpc}
NEEDS = {
    "s0_checks": "nothing", "s0_pilot": "frozen/scale.json, frozen/graphs/mechanism.json", "s0_morris": "nothing",
    "s1_front": "frozen/scale.json, frozen/pid_simc.json (s0_checks + freeze scale + freeze pid_simc)",
    "s1_rules": "frozen/wstar.json (select-w)",
    "s1_baselines": "frozen/rules_tuned.json (freeze rules_tuned)",
    "s2_tune": "gate G1 passed, frozen/rules_tuned.json, frozen/graphs/{mechanism,causal_sim,causal_data}.json",
    "s3_main": "frozen/hyper.json, frozen/power.json (select-hyper = G2) and PREREGISTRATION.md",
    "s3_secondary": "as s3_main", "s3_ablate": "as s3_main", "s4_stress": "s3_main done", "s5_robust": "s3_main done",
    "s5_stress": "s5_robust done", "s6_mpc": "frozen/wstar.json",
}
# heavy tasks get one part each; cheap ones are grouped
PER_PART = {"s0_checks": 3, "s0_morris": 2, "s1_front": 1, "s1_baselines": 3, "s4_stress": 7, "s5_stress": 7,
            "s6_mpc": 2}
HW = {"s0_pilot": "mixed", "s2_tune": "mixed", "s3_main": "mixed", "s3_secondary": "mixed", "s3_ablate": "mixed",
      "s5_robust": "mixed"}


def write_parts(batch: str, per_part: int | None = None):
    tasks = BATCHES[batch]()
    k = per_part or PER_PART.get(batch, 1)
    parts = json.loads(PARTS.read_text(encoding="utf-8")) if PARTS.exists() else {}
    parts[batch] = {"_about": f"{batch}: {len(tasks)} tasks, {k} per part. Needs: {NEEDS[batch]}. "
                              f"Hardware: {HW.get(batch, 'cpu')}."}
    for i in range(0, len(tasks), k):
        parts[batch][str(i // k + 1)] = tasks[i:i + k]
    PARTS.write_text(json.dumps(parts, indent=1), encoding="utf-8")
    print(f"{batch}: {len(tasks)} tasks in {len(parts[batch]) - 1} parts -> {PARTS}")
