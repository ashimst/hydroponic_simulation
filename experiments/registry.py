"""Every arm of the study, defined once (RESEARCH_DESIGN.md §5.4).

Stages
  s0   pilot for gate G1 (stability): MLP residual, GAT-mechanism, GAT-complete, pure PPO; one seed.
  s1   classical baselines (no learning): default / privileged / tuned rules, PID (SIMC, tuned),
       3-min references.
  s2   equal tuning grid (gamma x learning rate, 2 seeds, 1M steps) for four representative
       learners: mlp_residual, gat_complete, mmlp_complete, ppo_mlp. Every gat_* arm inherits
       gat_complete's configuration and every mmlp_* arm mmlp_complete's (favours the null).
  s3   main study in tiers:
         A (primary, n_A seeds from the G2 power analysis, cap 10): mlp_residual, gat_mechanism,
           gat_complete, gat_rewired_mechanism
         B (secondary, 5 seeds): gat_causal_sim, gat_causal_data, gat_rewired_causal_sim,
           gat_rewired_causal_data, mmlp_mechanism, mmlp_causal_sim, mmlp_causal_data, mmlp_complete,
           mlp_residual_matched, ppo_mlp
         C (ablations / robustness, 3 seeds): gat_self, gat_mechanism_noprop, mlp_residual_w_alt1/2
  s5   robust training (tier R, 5 seeds): {DR-wide, RARL+DR} x {mlp_residual, gat_mechanism}.
  (s4 stress tests and the s0/s1 tuning steps are task verbs, not arms.)

Graph policies: ``policy="gat"`` (HM-GATv2) or ``"mmlp"`` (masked MLP), with
``graph={"source": mechanism|causal_sim|causal_data|complete|self, "rewire": bool}``. A rewired graph
is redrawn from each training seed.

Learners train for ``MAIN_STEPS`` with checkpoints every ``CHECKPOINT_EVERY``; each
checkpoint is scored on the validation year, and the best one is the model (the final
one is reported too). Hyperparameters come from ``frozen/hyper.json`` (Stage 2) once it
exists, and n_A from ``frozen/power.json``.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field, replace
from pathlib import Path

STAGES = ("s0", "s1", "s2", "s3", "s5")
PLACEHOLDER_W = (0.25, 0.35, 0.2, 0.2)    # pilot / G0 runs before w* exists
MAIN_STEPS = 2_000_000
TUNE_STEPS = 1_000_000
CHECKPOINT_EVERY = 250_000
FROZEN = Path(__file__).resolve().parents[1] / "frozen"
SEEDS_CAP = 10


def _n_a() -> int:
    """Tier-A seeds from the G2 power analysis (frozen/power.json); 10 before it exists."""
    path = FROZEN / "power.json"
    return int(json.loads(path.read_text(encoding="utf-8"))["n_A"]) if path.exists() else SEEDS_CAP


SEEDS_A = tuple(range(_n_a()))        # fresh seeds; Stage 2 tuning uses 100, 101
SEEDS_MAIN = tuple(range(5))
SEEDS_ABL = tuple(range(3))
TUNE_SEEDS = (100, 101)
GAMMAS = (0.995, 0.999)
LRS = (1e-4, 3e-4)
SELECTED = "wstar"
MATCHED_ARCH = (266, 266)             # MLP actor with HM-GATv2's actor parameter count (~91k)


@dataclass
class Arm:
    name: str
    stage: str
    description: str
    agent: str = "ppo"                 # ppo | baseline
    policy: str = "mlp"                # mlp | gat (HM-GATv2) | mmlp (masked MLP)
    learner: str = ""                  # hyperparameter family (frozen/hyper.json key)
    graph: dict = field(default_factory=dict)
    wrappers: list = field(default_factory=lambda: ["shield"])
    weights: object = SELECTED         # "wstar" or an explicit 4-tuple / preference index
    algo_kwargs: dict = field(default_factory=dict)
    net_arch: tuple = (128, 128)
    controller: str | None = None      # baseline: do_nothing | rules_default | privileged | rules_tuned | pid_simc | pid_tuned
    dt_minutes: float | None = None    # 3-min classical references
    timesteps: int = MAIN_STEPS
    seeds: tuple = SEEDS_MAIN
    dr_scale: float | None = None      # training DR scale (None = the env default)
    rarl: bool = False
    tier: str = ""                     # A | B | C | R (Stage 3/5)

    @property
    def learns(self) -> bool:
        return self.agent != "baseline"

    @property
    def residual(self) -> bool:
        return "residual" in self.wrappers

    @property
    def structured(self) -> bool:
        return self.policy in ("gat", "mmlp")


_RES = ["shield", "residual"]


def _gat(source, rewire=False, graph=None, **kw):
    g = {"source": source, "rewire": rewire, **(graph or {})}
    return dict(policy="gat", learner="gat", graph=g, wrappers=_RES, **kw)


def _mmlp(source, **kw):
    return dict(policy="mmlp", learner="mmlp", graph={"source": source, "rewire": False}, wrappers=_RES, **kw)


ARMS: list[Arm] = [
    # ---- s0: pilot for gate G1 (one seed each, full 2M-step protocol, placeholder preference, default
    #      rules as the residual base, validation year only; the test years stay untouched)
    Arm("pilot_mlp_residual", "s0", "Pilot: MLP residual over the default rules.", learner="mlp_residual",
        wrappers=_RES, weights=PLACEHOLDER_W, seeds=(0,)),
    Arm("pilot_gat_mechanism", "s0", "Pilot: HM-GATv2 residual, mechanism-informed graph.", weights=PLACEHOLDER_W,
        seeds=(0,), **_gat("mechanism")),
    Arm("pilot_gat_complete", "s0", "Pilot: HM-GATv2 residual, complete graph.", weights=PLACEHOLDER_W,
        seeds=(0,), **_gat("complete")),
    Arm("pilot_ppo_mlp", "s0", "Pilot: pure PPO (MLP).", learner="ppo_mlp", weights=PLACEHOLDER_W, seeds=(0,)),

    # ---- s1: classical baselines (evaluated on val / test / hot) ----------------------------
    Arm("do_nothing", "s1", "All actuators off.", agent="baseline", controller="do_nothing", seeds=(0,)),
    Arm("rules_default", "s1", "Default rule firmware (lamp-compensated) on noisy sensors.", agent="baseline",
        controller="rules_default", seeds=(0,)),
    Arm("rules_privileged", "s1", "Default rules on the true state (sensor-noise ceiling).", agent="baseline",
        controller="privileged", seeds=(0,)),
    Arm("rules_tuned", "s1", "Rule setpoints tuned by CMA-ES under w* (the residual's base).", agent="baseline",
        controller="rules_tuned", seeds=(0,)),
    Arm("pid_simc", "s1", "PID loops tuned from step tests with SIMC rules.", agent="baseline",
        controller="pid_simc", seeds=(0,)),
    Arm("pid_tuned", "s1", "PID after CMA-ES refinement under w* (the selected front point).", agent="baseline",
        controller="pid_tuned", seeds=(0,)),
    Arm("pid_alt1", "s1", "PID tuned at alternative preference 1 (C1 robustness).", agent="baseline",
        controller="pid_alt1", weights="alt1", seeds=(0,)),
    Arm("pid_alt2", "s1", "PID tuned at alternative preference 2 (C1 robustness).", agent="baseline",
        controller="pid_alt2", weights="alt2", seeds=(0,)),
    Arm("rules_tuned_3min", "s1", "Tuned rules at a 3-min control period (reference).", agent="baseline",
        controller="rules_tuned", dt_minutes=3.0, seeds=(0,)),
    Arm("pid_tuned_3min", "s1", "Tuned PID at a 3-min control period (reference).", agent="baseline",
        controller="pid_tuned", dt_minutes=3.0, seeds=(0,)),

    # ---- s3 tier A: the primary family (H1-H4) ----------------------------------------------------
    Arm("mlp_residual", "s3", "PPO residual over the tuned rules (MLP 128x128); sees the rules' proposal.",
        learner="mlp_residual", wrappers=_RES, seeds=SEEDS_A, tier="A"),
    Arm("gat_mechanism", "s3", "HM-GATv2 residual, mechanism-informed graph (the proposal).", seeds=SEEDS_A, tier="A",
        **_gat("mechanism")),
    Arm("gat_complete", "s3", "HM-GATv2 residual, complete graph = full attention (structure control).", seeds=SEEDS_A,
        tier="A", **_gat("complete")),
    Arm("gat_rewired_mechanism", "s3", "HM-GATv2 residual, degree-preserving rewiring of the mechanism-informed graph (redrawn per seed).",
        seeds=SEEDS_A, tier="A", **_gat("mechanism", rewire=True)),
    # ---- s3 tier B: secondary, estimation only ----------------------------------------------------------
    Arm("gat_causal_sim", "s3", "HM-GATv2 residual, simulator causal graph.", seeds=SEEDS_MAIN, tier="B", **_gat("causal_sim")),
    Arm("gat_causal_data", "s3", "HM-GATv2 residual, data-derived causal graph (PCMCI+ on rig logs).", seeds=SEEDS_MAIN, tier="B", **_gat("causal_data")),
    Arm("gat_rewired_causal_sim", "s3", "HM-GATv2 residual, rewired simulator causal graph.", seeds=SEEDS_MAIN, tier="B",
        **_gat("causal_sim", rewire=True)),
    Arm("gat_rewired_causal_data", "s3", "HM-GATv2 residual, rewired data-derived causal graph.", seeds=SEEDS_MAIN, tier="B",
        **_gat("causal_data", rewire=True)),
    Arm("mmlp_mechanism", "s3", "Masked-MLP residual, mechanism-informed graph reach.", seeds=SEEDS_MAIN, tier="B",
        **_mmlp("mechanism")),
    Arm("mmlp_causal_sim", "s3", "Masked-MLP residual, simulator causal graph reach.", seeds=SEEDS_MAIN, tier="B", **_mmlp("causal_sim")),
    Arm("mmlp_causal_data", "s3", "Masked-MLP residual, data-derived causal graph reach.", seeds=SEEDS_MAIN, tier="B",
        **_mmlp("causal_data")),
    Arm("mmlp_complete", "s3", "Masked-MLP residual, complete reach (unstructured, width-matched).",
        seeds=SEEDS_MAIN, tier="B", **_mmlp("complete")),
    Arm("mlp_residual_matched", "s3", "MLP residual with HM-GATv2's actor parameter count (capacity control).",
        learner="mlp_residual", wrappers=_RES, net_arch=MATCHED_ARCH, seeds=SEEDS_MAIN, tier="B"),
    Arm("ppo_mlp", "s3", "Pure PPO (MLP), per-actuator Bernoulli actions.", learner="ppo_mlp", seeds=SEEDS_MAIN,
        tier="B"),
    # ---- s3 tier C: ablations and robustness to w --------------------------------------------------------
    Arm("gat_self", "s3", "Ablation: HM-GATv2 without edges (own node + mean-pooled context).", seeds=SEEDS_ABL,
        tier="C", **_gat("self")),
    Arm("gat_mechanism_noprop", "s3", "Ablation: GAT-mechanism without the rules' proposal on the actuator nodes.",
        seeds=SEEDS_ABL, tier="C", **_gat("mechanism", graph={"proposal": False})),
    Arm("mlp_residual_w_alt1", "s3", "MLP residual at alternative preference 1 (C1 robustness).",
        learner="mlp_residual", wrappers=_RES, weights="alt1", seeds=SEEDS_ABL, tier="C"),
    Arm("mlp_residual_w_alt2", "s3", "MLP residual at alternative preference 2 (C1 robustness).",
        learner="mlp_residual", wrappers=_RES, weights="alt2", seeds=SEEDS_ABL, tier="C"),

    # ---- s5 tier R: robust training ---------------------------------------------------------------------
    Arm("mlp_residual_drwide", "s5", "MLP residual trained with wide DR (full ranges + scale/availability).",
        learner="mlp_residual", wrappers=_RES, dr_scale=1.0, seeds=SEEDS_MAIN, tier="R"),
    Arm("gat_mechanism_drwide", "s5", "GAT-mechanism trained with wide DR.", dr_scale=1.0, seeds=SEEDS_MAIN, tier="R",
        **_gat("mechanism")),
    Arm("mlp_residual_rarl", "s5", "MLP residual, RARL adversary on the disturbance channel + wide DR.",
        learner="mlp_residual", wrappers=_RES, dr_scale=1.0, rarl=True, seeds=SEEDS_MAIN, tier="R"),
    Arm("gat_mechanism_rarl", "s5", "GAT-mechanism, RARL adversary + wide DR.", dr_scale=1.0, rarl=True,
        seeds=SEEDS_MAIN, tier="R", **_gat("mechanism")),
]

# ---- s2: equal tuning grid (gamma x lr x 2 seeds, 1M steps) for four representative learners ----------
LEARNER_TEMPLATES = {
    "mlp_residual": Arm("mlp_residual", "s2", "", learner="mlp_residual", wrappers=_RES),
    "gat": Arm("gat_complete", "s2", "", **_gat("complete")),
    "mmlp": Arm("mmlp_complete", "s2", "", **_mmlp("complete")),
    "ppo_mlp": Arm("ppo_mlp", "s2", "", learner="ppo_mlp"),
}
for _key, _t in LEARNER_TEMPLATES.items():
    for _g in GAMMAS:
        for _lr in LRS:
            ARMS.append(replace(_t, name=f"tune_{_key}_g{_g}_lr{_lr:g}", stage="s2",
                                description=f"Stage-2 tuning: {_t.name}, gamma {_g}, lr {_lr:g}",
                                algo_kwargs={"gamma": _g, "learning_rate": _lr}, timesteps=TUNE_STEPS,
                                seeds=TUNE_SEEDS))

REGISTRY = {a.name: a for a in ARMS}


def get(name: str) -> Arm:
    if name not in REGISTRY:
        raise KeyError(f"unknown arm {name!r}; run `python -m experiments list`")
    return REGISTRY[name]


def select(names=None, stage=None, tier=None) -> list[Arm]:
    if names:
        return [get(n) for n in names]
    return [a for a in ARMS if (stage is None or a.stage == stage) and (tier is None or a.tier == tier)]


def hyper(arm) -> dict:
    """Frozen Stage-2 hyperparameters of the arm's learner family (empty before Stage 2)."""
    if arm.stage == "s2":
        return {}
    path = FROZEN / "hyper.json"
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8")).get(arm.learner, {})
