"""Every arm of the study, defined once.

Stage "reward"     (run once) chooses the reward. One fixed-weight residual PPO
                   run per preference (``front_00`` .. ``front_14``) traces the
                   Pareto front of (yield, quality, electricity, consumables); a
                   grid of rule-controller setpoints gives the tuned-rules front. ``select-reward`` then picks the
                   quality-first Pareto-optimal operating point and writes its
                   weights w* to results/reward/selected.json.
Stage "benchmark"  every baseline and ablation, all trained and scored with w*.

Groups inside the benchmark: A baselines, B standard deep RL, C causal graph,
D structured / safe RL.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from .preference import EVAL_PREFERENCES

STAGES = ("reward", "benchmark", "graph")
GROUPS = {"R": "reward selection", "A": "baselines", "B": "standard deep RL",
          "C": "causal graph", "D": "structured / safe RL", "G": "mechanism-informed graph study"}
CHECKPOINTS = (125_000, 250_000, 500_000, 1_000_000, 1_500_000)   # + the final model: validation curve
BENCH_STEPS = 2_000_000
FRONT_STEPS = 2_000_000
BALANCED = (0.25, 0.25, 0.25, 0.25)

# Weight sources: "selected" = w* from select-reward, or an explicit 4-tuple.
SELECTED = "selected"


@dataclass
class Arm:
    name: str
    stage: str
    group: str
    description: str
    agent: str = "ppo"                 # ppo | rppo | sac | baseline
    policy: str = "mlp"                # mlp | graph | graph_flat
    graph: dict = field(default_factory=dict)
    wrappers: list = field(default_factory=lambda: ["shield"])   # applied in order
    weights: object = SELECTED
    algo_kwargs: dict = field(default_factory=dict)
    bc_pretrain: bool = False
    controller: str | None = None      # baseline: do_nothing | rule_based | privileged | rules_tuned | rules_grid
    timesteps: int = BENCH_STEPS
    seeds: tuple = (0, 1, 2)
    curve: bool = False                # save checkpoints and score them on validation scenarios

    @property
    def learns(self) -> bool:
        return self.agent != "baseline"

    @property
    def needs_selected(self) -> bool:
        return self.weights == SELECTED or self.controller == "rules_tuned"


_RES = ["shield", "residual"]
_G = {"graph": "causal"}

FRONT_PREFIX = "front_"
FRONT_ARMS = [
    Arm(f"{FRONT_PREFIX}{k:02d}", "reward", "R",
        "Front point: residual PPO (MLP) at w = (" + ", ".join(f"{x:.2f}" for x in w) + ")",
        wrappers=_RES, weights=tuple(float(x) for x in w), timesteps=FRONT_STEPS, seeds=(0,))
    for k, w in enumerate(EVAL_PREFERENCES)
]

ARMS: list[Arm] = [
    # ---- stage 1: reward selection ------------------------------------------------
    *FRONT_ARMS,
    Arm("rules_grid", "reward", "R", "72 rule-controller setpoint combinations: the tuned-rules front.",
        agent="baseline", controller="rules_grid", wrappers=[], weights=BALANCED, timesteps=0, seeds=(0,)),
    Arm("validate_wstar", "reward", "R", "Residual PPO on fixed w*, new seeds: the selected point should "
        "reproduce.", wrappers=_RES, seeds=(1, 2)),

    # ---- stage 2 / A: baselines ---------------------------------------------------
    Arm("do_nothing", "benchmark", "A", "All actuators off.", agent="baseline", controller="do_nothing",
        wrappers=[], timesteps=0, seeds=(0,)),
    Arm("rule_based", "benchmark", "A", "Default hysteresis rules on noisy sensors.", agent="baseline",
        controller="rule_based", wrappers=[], timesteps=0, seeds=(0,)),
    Arm("privileged_rules", "benchmark", "A", "Default rules on the true state (sensor-noise ceiling).",
        agent="baseline", controller="privileged", wrappers=[], timesteps=0, seeds=(0,)),
    Arm("rules_tuned", "benchmark", "A", "Best rules-grid setpoints under w* (the bar RL must clear).",
        agent="baseline", controller="rules_tuned", wrappers=[], timesteps=0, seeds=(0,)),
    Arm("pid_simc", "benchmark", "A", "PID loops tuned from step tests with SIMC rules (classical tuning).",
        agent="baseline", controller="pid_simc", wrappers=[], timesteps=0, seeds=(0,)),
    Arm("pid_tuned", "benchmark", "A", "PID after CMA-ES refinement of setpoints and gains on training years.",
        agent="baseline", controller="pid_tuned", wrappers=[], timesteps=0, seeds=(0,)),

    # ---- B: standard deep RL --------------------------------------------------------
    Arm("ppo_mlp", "benchmark", "B", "PPO, MLP, per-actuator Bernoulli actions, behind the shield."),
    Arm("rppo_lstm", "benchmark", "B", "Recurrent PPO (LSTM) for partial observability.", agent="rppo"),
    Arm("sac_threshold", "benchmark", "B", "SAC on a continuous relaxation thresholded at 0.5.", agent="sac"),

    # ---- C: causal graph -------------------------------------------------------------
    Arm("graph", "benchmark", "C", "Relational causal-graph policy: actuator-node readout, typed "
        "bidirectional relations, trend features.", policy="graph", graph=_G, wrappers=["shield", "trend"]),
    Arm("graph_flat", "benchmark", "C", "Ablation: flattened MLP head instead of actuator-node readout.",
        policy="graph_flat", graph=_G, wrappers=["shield", "trend"]),
    Arm("graph_notrend", "benchmark", "C", "Ablation: no trend features.", policy="graph", graph=_G),
    Arm("graph_oneway", "benchmark", "C", "Ablation: cause->effect relation only.", policy="graph",
        graph={"graph": "causal", "bidirectional": False}, wrappers=["shield", "trend"]),
    Arm("graph_random", "benchmark", "C", "Ablation: random graph with the causal edge count.", policy="graph",
        graph={"graph": "random"}, wrappers=["shield", "trend"]),

    # ---- D: structured / safe RL ---------------------------------------------------------
    Arm("mlp_residual", "benchmark", "D", "PPO picks follow / force-off / force-on over the rules.",
        wrappers=_RES),
    Arm("bc_ppo", "benchmark", "D", "PPO warm-started by behaviour cloning of the rules.", bc_pretrain=True),
    Arm("graph_residual", "benchmark", "D", "Causal-graph policy + residual over the rules.",
        policy="graph", graph=_G, wrappers=["shield", "residual", "trend"]),

    # ---- stage 3: mechanism-informed graph (MIG) study --------------------------------------
    # All residual over the rules, trained with w*, scored on the held-out year *and* along a
    # validation curve (training-year scenarios) for sample efficiency.
    Arm("mig_dag", "graph", "G", "MIG: acyclic causal graph, forward then backward sweep.",
        policy="mig", graph={"topology": "dag"}, wrappers=_RES, curve=True),
    Arm("mig_cyclic", "graph", "G", "MIG: causal graph with crop-feedback loops, 3 rounds.",
        policy="mig", graph={"topology": "cyclic"}, wrappers=_RES, curve=True),
    Arm("mig_random", "graph", "G", "MIG control: random graph, same edge count, 3 rounds.",
        policy="mig", graph={"topology": "random"}, wrappers=_RES, curve=True),
    Arm("mig_full", "graph", "G", "MIG control: complete graph (no structural prior), 3 rounds.",
        policy="mig", graph={"topology": "full", "typed": False}, wrappers=_RES, curve=True),
    Arm("mig_none", "graph", "G", "MIG control: per-node encoders, no message passing.",
        policy="mig", graph={"topology": "none"}, wrappers=_RES, curve=True),
    Arm("mig_dag_shared", "graph", "G", "MIG ablation: DAG with the critic sharing the graph encoder.",
        policy="mig", graph={"topology": "dag", "critic": "shared"}, wrappers=_RES, curve=True),
    Arm("mlp_residual_curve", "graph", "G", "Reference: MLP residual (benchmark winner) with a validation curve.",
        wrappers=_RES, curve=True),
]
REGISTRY = {a.name: a for a in ARMS}


def expand(names) -> list[str]:
    """``front`` stands for every front_NN arm."""
    out = []
    for n in names:
        out += [a.name for a in FRONT_ARMS] if n == "front" else [n]
    return out


def get(name: str) -> Arm:
    if name not in REGISTRY:
        raise KeyError(f"unknown arm {name!r}; run `python -m experiments list`")
    return REGISTRY[name]


def select(names=None, stage=None, groups=None) -> list[Arm]:
    if names:
        return [get(n) for n in expand(names)]
    arms = ARMS
    if stage:
        arms = [a for a in arms if a.stage == stage]
    if groups:
        arms = [a for a in arms if a.group in groups]
    return arms
