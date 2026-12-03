"""Morris elementary-effects screening of the simulator parameters (gate G0; docs/SENSITIVITY.md).

Parameters: every domain-randomised parameter, each over its full range
[lo, hi] (the provenance table). Design: r = 10 trajectories of k + 1 points on
a 4-level grid (Morris 1991; Campolongo et al. 2007), common random numbers
(the same scenarios and seeds at every point). Outputs: the 4 objectives and
the w-score of the default rules and of the privileged rules, averaged over
``N_SCEN`` training-year scenarios. Shards split the points; ``report``
combines the shards into mu* and sigma per parameter and output.
"""
from __future__ import annotations

import copy
import json
from pathlib import Path

import numpy as np

from hydroponics_env import EnvConfig
from hydroponics_env.config import randomized_parameters
from hydroponics_env.objectives import NAMES

from . import registry
from .evaluate import classical, evaluate, scenarios

R = 10
LEVELS = 4
N_SCEN = 4
CONTROLLERS = ("rules", "privileged")


def design(seed=0):
    """Morris trajectories in the unit hypercube: list of r arrays of shape (k+1, k)."""
    params = randomized_parameters()
    k = len(params)
    rng = np.random.default_rng(seed)
    delta = LEVELS / (2 * (LEVELS - 1))
    grid = np.arange(LEVELS) / (LEVELS - 1)
    trajs = []
    for _ in range(R):
        x = rng.choice(grid[grid <= 1 - delta + 1e-9], size=k)
        order = rng.permutation(k)
        sign = rng.choice([-1, 1], size=k)
        pts = [x.copy()]
        for j in order:
            x = x.copy()
            step = delta * sign[j]
            if not 0 <= x[j] + step <= 1:
                step = -step
            x[j] += step
            pts.append(x)
        trajs.append(np.array(pts))
    return params, trajs


def _config(params, u):
    cfg = EnvConfig()
    cfg.sim.domain_randomization = False
    for (sec, name, lo, hi), v in zip(params, u):
        setattr(getattr(cfg, sec), name, float(lo + v * (hi - lo)))
    return cfg


def morris_shard(shard: int, shards: int, smoke=False) -> dict:
    params, trajs = design()
    points = [(t, i, p) for t, tr in enumerate(trajs) for i, p in enumerate(tr)]
    mine = points[shard - 1::shards]
    if smoke:
        mine = mine[:1]
    scen = list(scenarios("tune"))[::3][:N_SCEN] if not smoke else list(scenarios("smoke"))
    w = np.array(registry.PLACEHOLDER_W)
    arm = registry.get("rules_default")
    out = []
    for t, i, u in mine:
        cfg = _config(params, u)
        row = {"traj": t, "point": i, "u": u.tolist()}
        for c in CONTROLLERS:
            res = evaluate(arm, w, "val", smoke=smoke, config=copy.deepcopy(cfg), scenario_list=scen,
                           controller_fn=(lambda env, c=c: classical("privileged" if c == "privileged" else "rules", env)))
            row[c] = {**res["objectives"], "score": res["score"], "crop_loss_rate": res["crop_loss_rate"]}
        out.append(row)
    return {"shard": shard, "shards": shards, "params": [f"{s}.{n}" for s, n, _, _ in params], "rows": out}


def report(rows: list[dict], params: list[str]) -> tuple[dict, str]:
    """mu* (mean |EE|) and sigma per parameter, output and controller, from complete trajectories."""
    by_traj = {}
    for r in rows:
        by_traj.setdefault(r["traj"], {})[r["point"]] = r
    outputs = list(NAMES) + ["score"]
    ee = {c: {o: {p: [] for p in params} for o in outputs} for c in CONTROLLERS}
    for t, pts in by_traj.items():
        if len(pts) != len(params) + 1:
            continue
        for i in range(len(params)):
            a, b = pts[i], pts[i + 1]
            du = np.array(b["u"]) - np.array(a["u"])
            j = int(np.argmax(np.abs(du)))
            for c in CONTROLLERS:
                for o in outputs:
                    ee[c][o][params[j]].append((b[c][o] - a[c][o]) / du[j])
    stats = {c: {o: {p: {"mu_star": float(np.mean(np.abs(v))) if v else None,
                         "sigma": float(np.std(v)) if v else None, "n": len(v)}
                     for p, v in ee[c][o].items()} for o in outputs} for c in CONTROLLERS}
    L = ["# Morris sensitivity screening", "",
         f"r = {R} trajectories, {LEVELS} levels, every DR parameter over its full range; outputs averaged over "
         f"{N_SCEN} training-year scenarios with common random numbers. mu* = mean |elementary effect| "
         "(per unit of the normalised range), sigma = its standard deviation (non-linearity / interaction).", ""]
    for c in CONTROLLERS:
        L += [f"## {c} controller: w-score", "", "| Parameter | mu* | sigma |", "|---|---|---|"]
        rows_ = sorted(stats[c]["score"].items(), key=lambda kv: -(kv[1]["mu_star"] or 0))
        for p, s in rows_:
            if s["mu_star"] is not None:
                L.append(f"| {p} | {s['mu_star']:.3f} | {s['sigma']:.3f} |")
        L.append("")
    return stats, "\n".join(L) + "\n"


def combine(results_dir: Path) -> str:
    rows, params = [], None
    for f in sorted(Path(results_dir).glob("shard_*/done.json")):
        d = json.loads(f.read_text(encoding="utf-8"))
        rows += d["rows"]
        params = d["params"]
    stats, md = report(rows, params)
    return md
