"""Pre-registered statistics (Agarwal et al. 2021 style, paired by scenario).

Scores are per (seed, scenario). Methods are compared on the same scenarios.

* ``iqm``: interquartile mean over all (seed, scenario) scores.
* ``paired_diff_ci``: IQM of the per-scenario difference between two methods
  (each method's per-scenario score averaged over its seeds), with a stratified
  bootstrap CI that resamples scenarios, and seeds within each method.
* ``prob_improvement``: P(X > Y) over random (seed, scenario) pairs on the same
  scenario, with a bootstrap CI.
* ``holm``: Holm-Bonferroni adjusted p-values over the family of claims.
"""
from __future__ import annotations

import numpy as np


def iqm(x) -> float:
    x = np.sort(np.asarray(x, dtype=float).ravel())
    n = len(x)
    lo, hi = int(np.floor(0.25 * n)), int(np.ceil(0.75 * n))
    return float(x[lo:hi].mean()) if hi > lo else float(x.mean())


def _matrix(scores: dict) -> np.ndarray:
    """{seed: [score per scenario]} -> [n_seeds, n_scenarios]."""
    return np.array([scores[s] for s in sorted(scores)], dtype=float)


def paired_diff_ci(a: dict, b: dict, n_boot=5000, alpha=0.05, seed=0, one_sided=False):
    """IQM over scenarios of (mean over seeds of a) - (mean over seeds of b); bootstrap CI."""
    A, B = _matrix(a), _matrix(b)
    rng = np.random.default_rng(seed)
    point = iqm(A.mean(0) - B.mean(0))
    n_sc = A.shape[1]
    boots = np.empty(n_boot)
    for i in range(n_boot):
        sc = rng.integers(0, n_sc, n_sc)
        sa = rng.integers(0, A.shape[0], A.shape[0])
        sb = rng.integers(0, B.shape[0], B.shape[0])
        boots[i] = iqm(A[sa][:, sc].mean(0) - B[sb][:, sc].mean(0))
    if one_sided:
        lo, hi = float(np.quantile(boots, alpha)), float("inf")
    else:
        lo, hi = float(np.quantile(boots, alpha / 2)), float(np.quantile(boots, 1 - alpha / 2))
    p = float(np.mean(boots <= 0)) if point > 0 else float(np.mean(boots >= 0))
    return {"diff_iqm": point, "ci_lo": lo, "ci_hi": hi, "p_boot": p if one_sided else min(1.0, 2 * p)}


def prob_improvement(a: dict, b: dict, n_boot=2000, seed=0):
    A, B = _matrix(a), _matrix(b)

    def poi(A, B):
        return float(np.mean([(A[:, j][:, None] > B[:, j][None, :]).mean()
                              + 0.5 * (A[:, j][:, None] == B[:, j][None, :]).mean() for j in range(A.shape[1])]))
    rng = np.random.default_rng(seed)
    point = poi(A, B)
    n = A.shape[1]
    boots = []
    for _ in range(n_boot):
        sc = rng.integers(0, n, n)
        boots.append(poi(A[rng.integers(0, A.shape[0], A.shape[0])][:, sc],
                         B[rng.integers(0, B.shape[0], B.shape[0])][:, sc]))
    return {"poi": point, "ci_lo": float(np.quantile(boots, 0.025)), "ci_hi": float(np.quantile(boots, 0.975))}


def holm(pvalues: dict) -> dict:
    items = sorted(pvalues.items(), key=lambda kv: kv[1])
    m = len(items)
    out, running = {}, 0.0
    for i, (k, p) in enumerate(items):
        running = max(running, min(1.0, (m - i) * p))
        out[k] = running
    return out


def performance_profile(scores: dict, taus) -> dict:
    """Fraction of (seed, scenario) scores above each threshold tau, per method."""
    return {m: [float(np.mean(_matrix(s) > t)) for t in taus] for m, s in scores.items()}
