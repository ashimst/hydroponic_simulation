"""Paper figures: benchmark, Pareto front, seasons, learning curves, ablations and
interpretability of the causal-graph policy.

    python -m experiments paper            # rollouts (cached) + every figure -> results/paper/

Interpretability rollouts run trained policies on held-out scenarios and record:
  * attention of every relational layer (graph policies),
  * input-gradient saliency of each actuator's "intervene vs follow the rules" logit,
  * which actuators the residual agent overrides, and when,
  * a full climate/actuator trace for the behaviour figure.
"""
from __future__ import annotations

import glob
import json
from pathlib import Path

import numpy as np

from hydroponics_env.objectives import NAMES, SCALE
from hydroponics_env.sensors import ACTUATOR_NAMES, OBS_NAMES

ROOT = Path("results")
OUT = ROOT / "paper"

# ---- palette (validated categorical slots; text never wears series colour) -----------------
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
SLOT = ["#257de0", "#f47230", "#00b894", "#6a4ce2", "#ee7fac", "#f2a600", "#008a17", "#ec4647"]
GROUP_COLOR = {"A": "#7a7a7a", "B": SLOT[1], "C": SLOT[2], "D": SLOT[0]}
GROUP_MARK = {"A": "s", "B": "^", "C": "o", "D": "D"}
GROUP_NAME = {"A": "Classical control (rules, PID)", "B": "Pure deep RL", "C": "Naive causal GNN (diagnostic)",
              "D": "Residual / structured RL"}
ARM_COLOR = {"rule_based": "#7a7a7a", "rules_tuned": "#3d3d3d", "mlp_residual": SLOT[0],
             "rppo_lstm": SLOT[1], "graph_residual": SLOT[2], "graph": SLOT[3], "ppo_mlp": SLOT[4]}
LABEL = {"rule_based": "Rules (default)", "rules_tuned": "Rules (tuned)", "privileged_rules": "Rules (privileged)",
         "do_nothing": "Do nothing", "mlp_residual": "MLP residual", "graph_residual": "Naive GNN residual",
         "rppo_lstm": "Recurrent PPO", "sac_threshold": "SAC", "ppo_mlp": "PPO (MLP)", "bc_ppo": "BC + PPO",
         "graph": "Naive GNN", "graph_notrend": "Naive GNN – trends", "graph_oneway": "Naive GNN – reverse msgs",
         "graph_random": "Naive GNN, random edges", "graph_flat": "Naive GNN – actuator readout",
         "pid_simc": "PID (SIMC)", "pid_tuned": "PID (SIMC + CMA-ES)",
         "mig_dag": "MIG-DAG", "mig_cyclic": "MIG-cyclic", "mig_random": "MIG, random edges",
         "mig_full": "MIG, complete graph", "mig_none": "MIG, no messages", "mig_dag_shared": "MIG-DAG, shared critic",
         "mlp_residual_curve": "MLP residual"}
OBJ_LABEL = {"yield_g": "Marketable yield (g/plant)", "quality": "Quality Q",
             "energy_kwh": "Energy (kWh/plant)", "resource_units": "Resources (units/plant)"}


def _style():
    import matplotlib as mpl
    mpl.rcParams.update({
        "font.size": 8.5, "axes.titlesize": 9.5, "axes.labelsize": 8.5, "axes.edgecolor": INK2,
        "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
        "grid.linewidth": 0.6, "axes.axisbelow": True, "lines.linewidth": 1.5, "legend.frameon": False,
        "figure.dpi": 110, "savefig.dpi": 220, "savefig.bbox": "tight", "font.family": "DejaVu Sans"})


def _save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"{name}.{ext}")
    import matplotlib.pyplot as plt
    plt.close(fig)
    print("wrote", OUT / f"{name}.png")


# ---- loading results -----------------------------------------------------------------------
def benchmark_runs():
    runs = {}
    for f in glob.glob(str(ROOT / "benchmark/*/seed_*/eval.json")):
        d = json.load(open(f))
        runs.setdefault(d["arm"], {"group": d["group"], "seeds": []})["seeds"].append(d["points"][0])
    return runs


def _w():
    return np.array(json.load(open(ROOT / "reward/selected.json"))["weights"])


# ---- figure: causal graph (structure, optionally weighted by attention) ---------------------
POS = {  # hand layout: actuators left, environment middle, plant right
    "a_heater": (0, 8), "a_cooler": (0, 7), "a_inlet": (0, 6), "a_exhaust": (0, 5), "a_light": (0, 4),
    "a_ph_up": (0, 2.6), "a_ph_down": (0, 1.8), "a_ec_up": (0, 1.0), "a_water": (0, 0.2),
    "time": (1.6, 9.2), "air_temp": (1.8, 7.0), "humidity": (2.6, 5.9), "co2": (2.8, 4.9), "light": (1.8, 4.2),
    "ph": (1.9, 2.4), "ec": (2.6, 1.4), "reservoir": (1.8, 0.3), "water_temp": (3.0, 3.2), "plant": (4.3, 4.0)}
NODE_LABEL = {"a_heater": "heater", "a_cooler": "evap. cooler", "a_inlet": "inlet fan", "a_exhaust": "exhaust fan",
              "a_light": "grow light", "a_ph_up": "pH up", "a_ph_down": "pH down", "a_ec_up": "EC up",
              "a_water": "water top-up", "air_temp": "air temp", "water_temp": "water temp",
              "reservoir": "volume", "light": "light / DLI", "plant": "plant\n(camera, heat dose)"}


def _draw_graph(ax, edge_value=None, cmap=None, vmax=None, title=""):
    from matplotlib.patches import FancyArrowPatch
    from experiments.policies.graph import _CAUSAL
    for s, d in _CAUSAL:
        (x0, y0), (x1, y1) = POS[s], POS[d]
        if edge_value is None:
            col, lw, alpha = INK2, 0.8, 0.55
        else:
            v = edge_value[(s, d)]
            col, lw, alpha = cmap(min(v / vmax, 1.0)), 0.5 + 3.5 * min(v / vmax, 1.0), 0.95
        ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=7, lw=lw, color=col,
                                     alpha=alpha, shrinkA=11, shrinkB=11, connectionstyle="arc3,rad=0.08"))
    for n, (x, y) in POS.items():
        act = n.startswith("a_")
        ax.scatter([x], [y], s=260 if n != "plant" else 520, marker="s" if act else "o", zorder=3,
                   color="#ffffff", edgecolors=SLOT[1] if act else (SLOT[6] if n == "plant" else SLOT[0]),
                   linewidths=1.6)
        ax.text(x + (-0.2 if act else 0.0), y + (0 if act else -0.42), NODE_LABEL.get(n, n.replace("_", " ")),
                ha="right" if act else "center", va="center" if act else "top", fontsize=7.5, color=INK)
    ax.set_xlim(-1.4, 5.1)
    ax.set_ylim(-0.6, 9.8)
    ax.axis("off")
    ax.set_title(title, loc="left")


def fig_causal_graph():
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(5.6, 5.2))
    _draw_graph(ax, title="Causal graph used by the policy (cause → effect; messages also flow back)")
    ax.text(-1.35, -0.55, "□ actuator node (on/off decided here)    ○ sensed state", fontsize=7.5, color=INK2)
    _save(fig, "fig1_causal_graph")


# ---- figure: Pareto front ------------------------------------------------------------------
def fig_front():
    import matplotlib.pyplot as plt
    sel = json.load(open(ROOT / "reward/selected.json"))
    grid = [p for p in json.load(open(ROOT / "reward/rules_grid/seed_0/eval.json"))["points"]]
    val = [json.load(open(f))["points"][0] for f in sorted(glob.glob(str(ROOT / "reward/validate_wstar/seed_*/eval.json")))]
    rules = sel["default_rules"]
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.8))
    pairs = [("quality", "yield_g"), ("energy_kwh", "resource_units")]
    for ax, (kx, ky) in zip(axes, pairs):
        ax.scatter([p["objectives"][kx] for p in grid], [p["objectives"][ky] for p in grid], s=14,
                   color="#b5b5b5", label="Rules, 73 setpoint combinations", zorder=2)
        feas = [p for p in sel["front"] if p["feasible"]]
        ax.scatter([p["objectives"][kx] for p in feas], [p["objectives"][ky] for p in feas], s=34,
                   color=SLOT[0], edgecolors="white", linewidths=1, label="RL, one run per weight vector", zorder=3)
        inf = [p for p in sel["front"] if not p["feasible"]]
        ax.scatter([p["objectives"][kx] for p in inf], [p["objectives"][ky] for p in inf], s=30, marker="x",
                   color=SLOT[7], label="RL, lost crops (infeasible)", zorder=3)
        ax.scatter([p["objectives"][kx] for p in val], [p["objectives"][ky] for p in val], s=40,
                   facecolors="none", edgecolors=SLOT[0], linewidths=1.4, label="w* retrained, seeds 1–2", zorder=4)
        op = sel["operating_point"]
        ax.scatter([op[kx]], [op[ky]], s=150, marker="*", color=INK, zorder=5, label="selected w*")
        ax.scatter([rules[kx]], [rules[ky]], s=46, marker="s", color="#7a7a7a", edgecolors=INK, zorder=5,
                   label="Default rules")
        ax.set_xlabel(OBJ_LABEL[kx])
        ax.set_ylabel(OBJ_LABEL[ky])
    axes[1].annotate("better", xy=(0.04, 0.06), xytext=(0.22, 0.24), xycoords="axes fraction",
                     arrowprops=dict(arrowstyle="->", color=INK2), color=INK2, fontsize=7.5)
    axes[0].annotate("better", xy=(0.96, 0.94), xytext=(0.76, 0.76), xycoords="axes fraction",
                     arrowprops=dict(arrowstyle="->", color=INK2), color=INK2, fontsize=7.5)
    axes[0].set_title("Yield vs quality", loc="left")
    axes[1].set_title("Energy vs resources", loc="left")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.1), fontsize=7.5)
    _save(fig, "fig2_pareto_front")


# ---- figure: benchmark ------------------------------------------------------------------------
def _arm_table(runs, w):
    rows = []
    for arm, r in runs.items():
        v = np.array([[p["objectives"][k] for k in NAMES] for p in r["seeds"]])
        sc = np.array([p["score"] for p in r["seeds"]])
        rows.append(dict(arm=arm, group=r["group"], v=v, score=sc, feasible=all(p["feasible"] for p in r["seeds"])))
    return sorted(rows, key=lambda r: r["score"].mean())


def fig_benchmark():
    import matplotlib.pyplot as plt
    rows = [r for r in _arm_table(benchmark_runs(), _w()) if r["arm"] != "do_nothing"]
    base = next(r for r in rows if r["arm"] == "rule_based")["v"].mean(0)
    fig, axes = plt.subplots(1, 5, figsize=(11.5, 4.4), sharey=True,
                             gridspec_kw=dict(width_ratios=[1.3, 1, 1, 1, 1], wspace=0.12))
    y = np.arange(len(rows))
    panels = [("score", "w* score (higher is better)")] + [(k, OBJ_LABEL[k]) for k in NAMES]
    for ax, (key, title) in zip(axes, panels):
        for i, r in enumerate(rows):
            vals = r["score"] if key == "score" else r["v"][:, NAMES.index(key)]
            c, m = GROUP_COLOR[r["group"]], GROUP_MARK[r["group"]]
            ax.scatter(vals, np.full(len(vals), i), s=12, color=c, alpha=0.45, marker=m, linewidths=0)
            ax.scatter([vals.mean()], [i], s=42, color=c, marker=m, edgecolors="white", linewidths=1, zorder=3)
        if key != "score":
            ax.axvline(base[NAMES.index(key)], color=INK2, lw=0.8, ls="--")
        better = "→ better" if key in ("score", "yield_g", "quality") else "← better"
        ax.set_title(f"{title}\n{better}", fontsize=8, loc="left")
        ax.grid(axis="y", visible=False)
    axes[0].set_yticks(y, [LABEL.get(r["arm"], r["arm"]) for r in rows])
    handles = [plt.Line2D([], [], marker=GROUP_MARK[g], color=GROUP_COLOR[g], ls="", markersize=6, label=GROUP_NAME[g])
               for g in "ABCD"]
    handles.append(plt.Line2D([], [], color=INK2, ls="--", lw=0.8, label="Default rules"))
    fig.legend(handles=handles, loc="lower center", ncol=5, bbox_to_anchor=(0.5, -0.06))
    fig.suptitle("Benchmark on the held-out year, all methods trained with w*  (large mark = mean, small = each seed)",
                 x=0.07, ha="left", fontsize=9.5)
    _save(fig, "fig3_benchmark")


def fig_ablation():
    import matplotlib.pyplot as plt
    runs = benchmark_runs()
    arms = ["graph", "graph_notrend", "graph_oneway", "graph_random", "graph_flat", "graph_residual"]
    fig, ax = plt.subplots(figsize=(5.4, 2.9))
    for i, a in enumerate(arms):
        sc = np.array([p["score"] for p in runs[a]["seeds"]])
        c = SLOT[2] if a != "graph" else SLOT[3]
        ax.scatter(sc, np.full(len(sc), i), s=14, color=c, alpha=0.5, linewidths=0)
        ax.scatter([sc.mean()], [i], s=46, color=c, edgecolors="white", zorder=3)
        ax.text(sc.max() + 0.006, i, f"{sc.mean():.3f}", va="center", fontsize=7.5, color=INK2)
    for a, ls in (("mlp_residual", "-"), ("rules_tuned", "--")):
        v = np.mean([p["score"] for p in runs[a]["seeds"]])
        ax.axvline(v, color=INK2, lw=0.8, ls=ls)
        ax.text(v, len(arms) - 0.35, LABEL[a], fontsize=7.5, color=INK2, ha="center")
    ax.set_yticks(range(len(arms)), ["Graph (full)", "– trend features", "– reverse messages",
                                      "random edges (same count)", "flat MLP head", "+ residual over rules"])
    ax.set_xlabel("w* score")
    ax.grid(axis="y", visible=False)
    ax.set_title("Graph-policy ablations (3 seeds each)", loc="left")
    _save(fig, "fig6_ablation")


# ---- figure: seasons -------------------------------------------------------------------------
def fig_season():
    import matplotlib.pyplot as plt
    runs = benchmark_runs()
    arms = ["rule_based", "rules_tuned", "mlp_residual", "graph_residual"]
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.2))
    for a in arms:
        eps = [e for p in runs[a]["seeds"] for e in p["episodes"]]
        doys = sorted({e["start_doy"] for e in eps})
        for ax, k in zip(axes, ("quality", "yield_g", "bolting")):
            m = [np.mean([e[k] for e in eps if e["start_doy"] == d]) for d in doys]
            ax.plot(doys, m, color=ARM_COLOR[a], ls="--" if a == "rules_tuned" else "-", marker="o", markersize=3,
                    label=LABEL[a])
    months = [1, 32, 60, 91, 121, 152, 182, 213, 244, 274, 305, 335]
    for ax, t in zip(axes, ("Quality Q", "Marketable yield (g/plant)", "Bolting fraction (heat)")):
        ax.set_title(t, loc="left")
        ax.set_xticks(months, list("JFMAMJJASOND"))
        ax.set_xlabel("Transplant month (held-out year)")
    axes[0].legend(fontsize=7.5, loc="lower left")
    _save(fig, "fig4_season")


# ---- figure: learning curves -----------------------------------------------------------------
def _curve(arm, grid):
    import pandas as pd
    ys = []
    for s in range(3):
        fs = glob.glob(str(ROOT / f"benchmark/{arm}/seed_{s}/monitor/*.monitor.csv"))
        if not fs:
            continue
        df = pd.concat([pd.read_csv(f, skiprows=1) for f in fs]).sort_values("t")
        steps = df["l"].cumsum().values
        r = df["r"].rolling(40, min_periods=5).mean().values
        ys.append(np.interp(grid, steps, r, left=np.nan, right=np.nan))
    return np.array(ys)


def fig_learning():
    import matplotlib.pyplot as plt
    grid = np.linspace(5e4, 2e6, 200)
    fig, ax = plt.subplots(figsize=(5.6, 3.3))
    for a in ["mlp_residual", "graph_residual", "rppo_lstm", "graph", "ppo_mlp"]:
        y = _curve(a, grid)
        ax.fill_between(grid, np.nanmin(y, 0), np.nanmax(y, 0), color=ARM_COLOR[a], alpha=0.13, linewidth=0)
        ax.plot(grid, np.nanmean(y, 0), color=ARM_COLOR[a])
        ax.text(grid[-1] * 1.01, np.nanmean(y, 0)[-1], LABEL[a], fontsize=7.5, va="center", color=INK)
    ax.set_xlabel("Training steps (15-min control steps)")
    ax.set_ylabel("Episode reward under w*")
    ax.set_xlim(0, 2.45e6)
    ax.set_title("Training curves (mean of 3 seeds, band = min–max)", loc="left")
    _save(fig, "fig5_learning_curves")


# ---- interpretability rollouts -----------------------------------------------------------------
def _hot_doy():
    eps = benchmark_runs()["rule_based"]["seeds"][0]["episodes"]
    return min(eps, key=lambda e: e["quality"])["start_doy"]


def rollout(arm_name, seed, doy, eval_seed=1000):
    import torch
    from experiments import agents
    from experiments.envs import ResidualOverRules, find_wrapper, make_env, weather_split
    from experiments.policies.graph import RelationalAttention
    from experiments.registry import get
    arm = get(arm_name)
    model = None if arm.controller else agents.load_model(arm, ROOT / f"benchmark/{arm_name}/seed_{seed}/model.zip")
    env = make_env(arm, eval_seed, train=False, weights=_w())
    res = find_wrapper(env, ResidualOverRules)
    base_log = []
    if res is not None:
        decide = res.rules.decide
        res.rules.decide = lambda s: base_log.append(np.asarray(decide(s))) or base_log[-1]
    att, hooks = [], []
    if model is not None:
        for mod in model.policy.modules():
            if isinstance(mod, RelationalAttention):
                def hook(m, inp, out, store=att):
                    h = inp[0]
                    z = m.lin(h)
                    sc = m.att_dst(z) + m.att_src(z).transpose(1, 2)
                    store.append(torch.softmax(torch.nn.functional.leaky_relu(sc, 0.2) + m.mask, -1)[0].cpu().numpy())
                hooks.append(mod.register_forward_hook(hook))
    obs, _ = env.reset(seed=eval_seed, options={"start_doy": doy, "year": weather_split()[1]})
    if arm.controller:
        from controllers import RuleBased
        ctrl = RuleBased()
    keys = ["temperature", "humidity", "outdoor_temp", "outdoor_rh", "q_bolting", "quality", "hour", "day"]
    rec = {k: [] for k in keys + ["act", "base", "obs", "att"]}
    n_att = len(hooks)
    while True:
        a = ctrl.act(obs, 0) if arm.controller else model.predict(obs, deterministic=True)[0]
        rec["obs"].append(obs.copy())
        obs, _, te, tr, info = env.step(a)
        for k in keys:
            rec[k].append(info[k])
        rec["act"].append([info[f"act_{n}"] for n in ACTUATOR_NAMES])
        if res is not None:
            rec["base"].append(base_log[-1])
        if n_att:
            rec["att"].append(np.stack(att[-n_att:]))
            att.clear()
        if te or tr:
            break
    for h in hooks:
        h.remove()
    out = {k: np.array(v) for k, v in rec.items() if len(v)}
    out["model"] = model
    return out


def saliency(model, obs, stride=6):
    """Mean |d(intervene logit)/d input| per actuator (residual policies): [N_ACT, obs_dim]."""
    import torch
    x = torch.as_tensor(obs[::stride], dtype=torch.float32, device=model.device).requires_grad_(True)
    dist = model.policy.get_distribution(x)
    logits = torch.stack([d.logits for d in dist.distribution], 1)          # [B, N_ACT, 3]
    intervene = torch.logsumexp(logits[..., 1:], -1) - logits[..., 0]
    rows = []
    for i in range(intervene.shape[1]):
        g, = torch.autograd.grad(intervene[:, i].sum(), x, retain_graph=True)
        rows.append(g.abs().mean(0).cpu().numpy())
    return np.array(rows)


def collect(force=False):
    cache = OUT / "interp.npz"
    if cache.exists() and not force:
        return dict(np.load(cache, allow_pickle=True))
    hot = _hot_doy()
    doys = {"winter": 15, "hot": hot, "monsoon": 204}
    data = {"doys": doys}
    for arm in ("mlp_residual", "graph_residual"):
        sal, ovr, att_hour, att_mean, hours = [], [], [], [], []
        for seed in range(3):
            for season, doy in doys.items():
                r = rollout(arm, seed, doy)
                print(f"  {arm} seed {seed} {season}: Q {r['quality'][-1]:.3f}")
                sal.append(saliency(r["model"], r["obs"]))
                ovr.append(np.stack([(r["act"] != r["base"]).astype(float), np.repeat(r["hour"][:, None], 9, 1)]))
                if season == "hot" and seed == 0:
                    data[f"trace_{arm}"] = {k: r[k] for k in ("temperature", "humidity", "outdoor_temp", "q_bolting",
                                                              "act", "day", "hour")}
                if "att" in r:
                    att_mean.append(r["att"].mean(0))                              # [L*R, N, N]
                    hours.append(r["hour"])
                    att_hour.append(r["att"])
        data[f"sal_{arm}"] = np.mean(sal, 0)
        data[f"ovr_{arm}"] = np.concatenate(ovr, 1)
        if att_mean:
            data["att_mean"] = np.mean(att_mean, 0)
            A = np.concatenate(att_hour, 0)
            H = np.floor(np.concatenate(hours)).astype(int) % 24
            data["att_by_hour"] = np.stack([A[H == h].mean(0) for h in range(24)])     # [24, L*R, N, N]
    r = rollout("rule_based", 0, hot)
    data["trace_rule_based"] = {k: r[k] for k in ("temperature", "humidity", "outdoor_temp", "q_bolting", "act",
                                                  "day", "hour")}
    np.savez(cache, **data)
    return dict(np.load(cache, allow_pickle=True))


# ---- figure: interpretability ------------------------------------------------------------------
INPUT_GROUPS = [("air temp", ["temperature"]), ("humidity", ["humidity"]), ("CO2", ["co2"]), ("light (LDR)", ["ldr"]),
                ("DLI 24 h", ["dli_24h"]), ("heat dose", ["heat_dose"]), ("pH", ["pH"]), ("EC", ["EC"]),
                ("water temp", ["water_temp"]), ("volume", ["volume"]),
                ("camera", ["pixel_area", "greenness", "health_index", "tipburn_index", "camera_staleness"]),
                ("time of day", ["hour_sin", "hour_cos"]), ("crop age", ["crop_progress"]),
                ("previous actions", [n for n in OBS_NAMES if n.startswith("prev_")])]


# Each actuator's *mechanism set*: the sensed variables it directly changes in the causal graph.
MECHANISM_SET = {"ph_up": ["pH"], "ph_down": ["pH"], "ec_up": ["EC", "pH"],
                 "inlet_fan": ["air temp", "humidity", "CO2"], "exhaust_fan": ["air temp", "humidity", "CO2"],
                 "light": ["light (LDR)", "DLI 24 h", "air temp"], "heater": ["air temp"],
                 "water_up": ["volume", "EC", "pH"], "cooler": ["air temp", "humidity", "CO2"]}


def mechanism_locality(sal):
    """Per actuator: share of input-gradient saliency on its mechanism set (1 = fully local).

    Uniform saliency over the 14 input groups would give |set| / 14 (0.07-0.21)."""
    m = _grouped_saliency(sal)
    groups = [g for g, _ in INPUT_GROUPS]
    return {a: float(sum(m[i, groups.index(g)] for g in MECHANISM_SET[a])) for i, a in enumerate(ACTUATOR_NAMES)}


def _grouped_saliency(sal):
    from experiments.envs import TREND_ENTRIES
    names = list(OBS_NAMES) + ([f"trend_{n}" for n in TREND_ENTRIES] if sal.shape[1] > len(OBS_NAMES) else [])
    cols = []
    for _, feats in INPUT_GROUPS:
        idx = [names.index(f) for f in feats] + [names.index(f"trend_{f}") for f in feats if f"trend_{f}" in names]
        cols.append(sal[:, idx].sum(1))
    m = np.array(cols).T
    return m / m.sum(1, keepdims=True)


def fig_saliency(d):
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.9), sharey=True)
    acts = [a.replace("_", " ") for a in ACTUATOR_NAMES]
    for ax, arm in zip(axes, ("mlp_residual", "graph_residual")):
        m = _grouped_saliency(d[f"sal_{arm}"])
        im = ax.imshow(m, cmap="Blues", vmin=0, vmax=0.45, aspect="auto")
        ax.set_xticks(range(len(INPUT_GROUPS)), [g for g, _ in INPUT_GROUPS], rotation=50, ha="right")
        ax.set_yticks(range(len(acts)), acts)
        ax.grid(False)
        for i in range(m.shape[0]):
            j = int(np.argmax(m[i]))
            ax.text(j, i, f"{m[i, j]:.2f}", ha="center", va="center", fontsize=6.5, color="white")
        ax.set_title(f"{LABEL[arm]}: what each actuator's override decision depends on", loc="left", fontsize=8.5)
    fig.colorbar(im, ax=axes, fraction=0.025, label="share of input-gradient saliency (row sums to 1)")
    _save(fig, "fig7_saliency")


def fig_attention(d):
    import matplotlib.pyplot as plt
    import matplotlib as mpl
    from experiments.policies.graph import NODE_INDEX, _CAUSAL, adjacency
    A = adjacency("causal").numpy()
    att = d["att_mean"]                                   # [layers*2, N, N]; even = causal, odd = reverse
    fwd, rev = att[0::2].mean(0), att[1::2].mean(0)
    indeg_f, indeg_r = A.sum(1), A.T.sum(1)
    # relative attention: weight x in-degree (1.0 = uniform share)
    val = {}
    for s, d_ in _CAUSAL:
        i, j = NODE_INDEX[d_], NODE_INDEX[s]
        val[(s, d_)] = 0.5 * (fwd[i, j] * indeg_f[i] + rev[j, i] * indeg_r[j])
    cmap = mpl.colormaps["Blues"]
    fig = plt.figure(figsize=(11.5, 5.0))
    ax = fig.add_axes([0.0, 0.0, 0.5, 0.95])
    _draw_graph(ax, val, cmap=lambda v: cmap(0.25 + 0.75 * v), vmax=2.0,
                title="Learned attention on causal edges (graph residual)")
    ax.text(-1.35, -0.55, "edge darkness/width = attention relative to a uniform share (1.0 = uniform)",
            fontsize=7.5, color=INK2)
    # time-of-day attention for three actuators (reverse relation, last layer: what the actuator listens to)
    byh = d["att_by_hour"]                                # [24, L*2, N, N]
    last_rev = byh[:, -1]
    for k, (act, title) in enumerate((("a_cooler", "Evaporative cooler listens to"),
                                      ("a_inlet", "Inlet fan listens to"), ("a_light", "Grow light listens to"))):
        axk = fig.add_axes([0.58, 0.69 - 0.31 * k, 0.38, 0.22])
        i = NODE_INDEX[act]
        srcs = [n for n, j in NODE_INDEX.items() if A.T[i, j] > 0]
        for c, s in zip(SLOT, srcs):
            y = last_rev[:, i, NODE_INDEX[s]]
            axk.plot(range(24), y, color=c)
            axk.text(23.4, y[-1], NODE_LABEL.get(s, s.replace("_", " ")), fontsize=7, va="center")
        axk.set_xlim(0, 27.5)
        axk.set_ylim(0, 1)
        axk.set_xticks([0, 6, 12, 18, 23])
        axk.set_title(title, loc="left", fontsize=8.5)
        if k == 2:
            axk.set_xlabel("Hour of day")
    _save(fig, "fig8_attention")


def fig_overrides(d):
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.2), sharey=True)
    for ax, arm in zip(axes, ("mlp_residual", "graph_residual")):
        o = d[f"ovr_{arm}"]                                  # [2, T, N_ACT]: override flag, hour
        flag, hour = o[0], np.floor(o[1, :, 0]).astype(int) % 24
        m = np.array([flag[hour == h].mean(0) for h in range(24)]).T
        im = ax.imshow(m, cmap="Blues", vmin=0, vmax=1, aspect="auto")
        ax.set_yticks(range(len(ACTUATOR_NAMES)), [a.replace("_", " ") for a in ACTUATOR_NAMES])
        ax.set_xticks([0, 6, 12, 18, 23])
        ax.set_xlabel("Hour of day")
        ax.grid(False)
        ax.set_title(f"{LABEL[arm]}: how often it overrides the rules", loc="left", fontsize=8.5)
    fig.colorbar(im, ax=axes, fraction=0.025, label="fraction of steps overridden")
    _save(fig, "fig9_overrides")


def fig_trace(d):
    import matplotlib.pyplot as plt
    arms = ["rule_based", "mlp_residual", "graph_residual"]
    tr = {a: d[f"trace_{a}"].item() if hasattr(d[f"trace_{a}"], "item") else d[f"trace_{a}"] for a in arms}
    t0 = 20 * 96
    sl = slice(t0, t0 + 3 * 96)
    fig, axes = plt.subplots(3, 1, figsize=(9.5, 6.0), sharex=True,
                             gridspec_kw=dict(height_ratios=[1.4, 1.1, 1.0]))
    x = np.arange(sl.stop - sl.start) / 4.0
    axes[0].plot(x, tr["rule_based"]["outdoor_temp"][sl], color="#b5b5b5", lw=1.2, label="Outdoors")
    for a in arms:
        axes[0].plot(x, tr[a]["temperature"][sl], color=ARM_COLOR[a], label=LABEL[a])
        axes[2].plot(x, tr[a]["q_bolting"][: sl.stop][-len(x):], color=ARM_COLOR[a], label=LABEL[a])
    axes[0].axhline(24, color=INK2, lw=0.7, ls=":")
    axes[0].text(x[-1], 24.3, "24 °C bolting base", fontsize=7, color=INK2, ha="right")
    axes[0].set_ylabel("Air temp (°C)")
    axes[0].legend(ncol=4, fontsize=7.5, loc="upper left")
    acts = ["cooler", "inlet_fan", "exhaust_fan", "light", "heater"]
    for k, a in enumerate(arms):
        act = tr[a]["act"][sl]
        for j, name in enumerate(acts):
            on = act[:, ACTUATOR_NAMES.index(name)] > 0
            yb = j * 3.4 + k
            axes[1].fill_between(x, yb, yb + 0.85, where=on, color=ARM_COLOR[a], step="post", linewidth=0)
    axes[1].set_yticks([j * 3.4 + 1.4 for j in range(len(acts))], [a.replace("_", " ") for a in acts])
    axes[1].set_ylim(-0.4, len(acts) * 3.4)
    axes[1].grid(False)
    axes[1].set_title("Actuators on (one row per controller, same colours as above)", loc="left", fontsize=8.5)
    axes[2].set_ylabel("Bolting fraction")
    axes[2].set_xlabel("Hours (days 21–23 of the hottest-start crop cycle)")
    axes[0].set_title("Hot-season behaviour: rules vs learned residual policies", loc="left")
    _save(fig, "fig10_trace")


def fig_chatter():
    import matplotlib.pyplot as plt
    recs = {}
    for f in glob.glob(str(ROOT / "*/*/seed_*/chatter.json")):
        r = json.load(open(f))
        recs.setdefault(r["arm"], []).append(r)
    if not recs:
        print("(chatter figure skipped: run python -m experiments.chatter first)")
        return
    groups = {a: d["group"] for a, d in benchmark_runs().items()}
    rows = sorted(recs, key=lambda a: np.mean([r["relay_switches_per_day"] for r in recs[a]]))
    fig, ax = plt.subplots(figsize=(5.6, 0.3 * len(rows) + 1.0))
    for i, a in enumerate(rows):
        v = np.array([r["relay_switches_per_day"] for r in recs[a]])
        g = groups.get(a, "G")
        c, m = GROUP_COLOR.get(g, SLOT[3]), GROUP_MARK.get(g, "o")
        ax.scatter(v, np.full(len(v), i), s=12, color=c, alpha=0.45, marker=m, linewidths=0)
        ax.scatter([v.mean()], [i], s=42, color=c, marker=m, edgecolors="white", zorder=3)
    ax.set_yticks(range(len(rows)), [LABEL.get(a, a) for a in rows])
    ax.set_xlabel("Relay switches per day (fans, heater, lamp, cooler)  ← less wear")
    ax.grid(axis="y", visible=False)
    ax.set_title("Actuator chatter on the held-out year", loc="left")
    _save(fig, "fig11_chatter")


def main(force=False):
    _style()
    fig_causal_graph()
    fig_front()
    fig_benchmark()
    fig_season()
    fig_learning()
    fig_ablation()
    fig_chatter()
    d = collect(force)
    fig_saliency(d)
    loc = {arm: mechanism_locality(d[f"sal_{arm}"]) for arm in ("mlp_residual", "graph_residual")}
    (OUT / "mechanism_locality.json").write_text(json.dumps(loc, indent=2), encoding="utf-8")
    for arm, v in loc.items():
        print(f"mechanism locality {arm}: mean {np.mean(list(v.values())):.2f}  " +
              "  ".join(f"{k} {x:.2f}" for k, x in v.items()))
    fig_attention(d)
    fig_overrides(d)
    fig_trace(d)


if __name__ == "__main__":
    main()
