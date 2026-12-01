"""Pareto front tools: dominance, hypervolume, and the quality-first operating point.

All functions take points as rows of ``[yield_g, quality, -energy, -resources]``
divided by ``objectives.SCALE``: every axis "higher is better", dimensionless and
relative to the default rule controller. Nothing here uses prices or a currency.
"""
from __future__ import annotations

import numpy as np

from hydroponics_env.objectives import SCALE, as_maximisation

# Hypervolume reference: nothing harvested, zero quality, twice the rule controller's use
REFERENCE = np.array([0.0, 0.0, -2.0, -2.0])


def to_space(objectives: dict) -> np.ndarray:
    return as_maximisation(objectives) / SCALE


def dominates(a, b) -> bool:
    return bool(np.all(a >= b) and np.any(a > b))


def non_dominated(P: np.ndarray) -> np.ndarray:
    """Boolean mask of the rows of P that no other row dominates."""
    P = np.asarray(P, dtype=float)
    keep = np.ones(len(P), dtype=bool)
    for i in range(len(P)):
        for j in range(len(P)):
            if i != j and dominates(P[j], P[i]):
                keep[i] = False
                break
    return keep


def hypervolume(P: np.ndarray, ref: np.ndarray = REFERENCE) -> float:
    """Exact hypervolume (maximisation) dominated by P and bounded below by ``ref``.

    Recursive dimension sweep; fine for the tens of points a front has here.
    """
    P = np.asarray(P, dtype=float)
    if len(P) == 0:
        return 0.0
    P = P[np.all(P > ref, axis=1)]
    if len(P) == 0:
        return 0.0
    P = P[non_dominated(P)]
    return _hv(P, np.asarray(ref, dtype=float))


def _hv(P, ref):
    d = P.shape[1]
    if d == 1:
        return float(P[:, 0].max() - ref[0])
    order = np.argsort(-P[:, -1])                       # sweep the last axis from the top
    P = P[order]
    vol = 0.0
    for k in range(len(P)):
        top = P[k, -1]
        bottom = P[k + 1, -1] if k + 1 < len(P) else ref[-1]
        if top > bottom:
            vol += _hv(P[:k + 1, :-1], ref[:-1]) * (top - bottom)
    return vol


def mean_gain(objectives: dict, baseline: dict | None) -> float:
    """Average improvement over the baseline across the four normalised axes (unitless)."""
    p = to_space(objectives)
    return float(np.mean(p - to_space(baseline))) if baseline else float(np.mean(p))


def select_operating_point(points: list[dict], q_floor: float, baseline: dict | None = None):
    """Quality first, then a Pareto improvement over the baseline; no prices involved.

    1. Feasible points (no crop lost); if none, relax to the best survival rate.
    2. Their non-dominated set.
    3. Quality >= ``q_floor`` (if none, the highest-quality point).
    4. Prefer points that dominate the ``baseline`` (default rules) on all four objectives.
    5. Among those, the largest average normalised gain over the baseline.
    Returns (index, reason).
    """
    feasible = [i for i, p in enumerate(points) if p["feasible"]]
    relaxed = ""
    if not feasible:
        best_s = max(p.get("survival", 0.0) for p in points)
        feasible = [i for i, p in enumerate(points) if p.get("survival", 0.0) >= best_s - 1e-9]
        relaxed = f" [no point kept every crop: relaxed to survival {best_s:.2f}]"
    space = np.array([to_space(points[i]["objectives"]) for i in feasible])
    front = [feasible[k] for k in np.flatnonzero(non_dominated(space))]
    eligible = [i for i in front if points[i]["objectives"]["quality"] >= q_floor]
    if not eligible:
        best = max(front, key=lambda i: points[i]["objectives"]["quality"])
        return best, f"no front point reached quality {q_floor:.3f}; took the highest-quality one" + relaxed
    gain = lambda i: mean_gain(points[i]["objectives"], baseline)  # noqa: E731
    if baseline:
        base = to_space(baseline)
        better = [i for i in eligible if dominates(to_space(points[i]["objectives"]), base)]
        if better:
            return max(better, key=gain), (f"largest mean gain among {len(better)} front points with quality >= "
                                          f"{q_floor:.3f} that beat the default rules on all four objectives"
                                          + relaxed)
    return max(eligible, key=gain), (f"largest mean gain among {len(eligible)} front points with quality >= "
                                     f"{q_floor:.3f} (none beat the default rules on all four)" + relaxed)


def exchange_rates(weights) -> dict:
    """What w* says in physical units: how much of each objective trades for one gram of yield."""
    w = np.asarray(weights, dtype=float) / SCALE        # utility per physical unit
    if w[0] <= 0:
        return {}
    return {"kwh_per_g": float(w[0] / w[2]) if w[2] > 0 else float("inf"),
            "resource_units_per_g": float(w[0] / w[3]) if w[3] > 0 else float("inf"),
            "g_per_0p1_quality": float(0.1 * w[1] / w[0])}


def bootstrap_ci(values, n=2000, alpha=0.05, seed=0):
    v = np.asarray(values, dtype=float)
    if len(v) < 2:
        return float(v.mean()), float(v.mean()), float(v.mean())
    rng = np.random.default_rng(seed)
    means = rng.choice(v, size=(n, len(v)), replace=True).mean(axis=1)
    return float(v.mean()), float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2))
