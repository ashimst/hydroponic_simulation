"""Tuning classical controllers: one CMA-ES protocol for the PID and the rules.

Both baselines get the same budget and the same selection rule, so the
comparison with the learners (and between them) is fair:

  * search space: setpoints within agronomic limits (bounds that are physical or
    agronomic limits, not tuning conveniences) and, for the PID, one log2 gain
    multiplier per loop in [1/16, 16] around the SIMC gains;
  * objective: the w-score on the 12 ``tune`` scenarios (training years), with
    every lost crop costing 2.0 (crop loss is a hard constraint);
  * ``RESTARTS`` independent CMA-ES runs of ``GENERATIONS`` generations; the
    restart whose best point scores highest on the validation year is kept;
  * parameters that end within 2 % of a bound are reported (``at_bound``).
"""
from __future__ import annotations

import math
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace

import numpy as np

from controllers import PIDGains, RuleSetpoints

from . import registry
from .evaluate import classical, evaluate, run_episode, scenarios, summarise
from .envs import make_env

GENERATIONS = 20
RESTARTS = 2
LOSS_PENALTY = 2.0

# Agronomic / physical limits (not tuning conveniences)
PID_SETPOINTS = {"T_heat": (8.0, 22.0), "T_vent": (18.0, 32.0), "T_evap": (20.0, 34.0), "rh_max": (70.0, 98.0),
                 "evap_max_rh": (40.0, 95.0), "ec_sp": (0.8, 2.6), "ph_sp": (5.2, 6.6), "ph_band": (0.02, 0.5),
                 "level_sp": (0.4, 0.95), "dli_sp": (0.0, 30.0), "dim_par": (0.0, 200.0),
                 "light_start_h": (0.0, 12.0), "light_end_h": (12.0, 24.0)}
PID_GAIN_GROUPS = {"heat": ("heat_kp",), "vent": ("vent_kp", "rh_kp"), "evap": ("evap_kp",), "ec": ("ec_kp",),
                   "ph": ("ph_kp",), "level": ("level_kp",), "dli": ("dli_kp",)}
LOG2_GAIN = 4.0
RULE_SETPOINTS = {"heater_on_C": (8.0, 22.0), "cooling_on_C": (18.0, 32.0), "evap_cool_on_C": (20.0, 34.0),
                  "evap_cool_max_rh": (40.0, 95.0), "dehumidify_on_rh": (70.0, 98.0),
                  "light_start_h": (0.0, 12.0), "light_end_h": (12.0, 24.0), "supplement_below_par": (0.0, 200.0),
                  "ec_low": (0.8, 2.6), "ph_low": (5.0, 6.2), "ph_high": (5.8, 7.0), "refill_fraction": (0.4, 0.95)}


# ---- parameterisations (unbounded x <-> bounded controller parameters) -------------------------
def _squash(v, lo, hi):
    return lo + (hi - lo) * (math.tanh(v) + 1.0) / 2.0


def _unsquash(p, lo, hi):
    return math.atanh(min(max(2.0 * (p - lo) / (hi - lo) - 1.0, -0.999), 0.999))


class PIDSpace:
    kind = "pid"

    def __init__(self, base: PIDGains):
        self.base = base
        self.names = list(PID_SETPOINTS) + list(PID_GAIN_GROUPS)

    def decode(self, x) -> PIDGains:
        kw = {n: _squash(v, *PID_SETPOINTS[n]) for n, v in zip(PID_SETPOINTS, x)}
        for (grp, names), v in zip(PID_GAIN_GROUPS.items(), x[len(PID_SETPOINTS):]):
            for n in names:
                kw[n] = getattr(self.base, n) * 2.0 ** (LOG2_GAIN * math.tanh(v))
        return replace(self.base, **kw)

    def encode(self, g: PIDGains) -> np.ndarray:
        return np.array([_unsquash(getattr(g, n), *PID_SETPOINTS[n]) for n in PID_SETPOINTS]
                        + [0.0] * len(PID_GAIN_GROUPS))

    def controller(self, params):
        return lambda env: classical("pid", env, gains=params)

    def as_dict(self, params):
        return params.as_dict()


class RuleSpace:
    kind = "rules"

    def __init__(self, base: RuleSetpoints | None = None):
        self.base = base or RuleSetpoints()
        self.names = list(RULE_SETPOINTS)

    def decode(self, x) -> RuleSetpoints:
        return replace(self.base, **{n: _squash(v, *RULE_SETPOINTS[n]) for n, v in zip(RULE_SETPOINTS, x)})

    def encode(self, sp: RuleSetpoints) -> np.ndarray:
        return np.array([_unsquash(getattr(sp, n), *RULE_SETPOINTS[n]) for n in RULE_SETPOINTS])

    def controller(self, params):
        return lambda env: classical("rules", env, setpoints=params)

    def as_dict(self, params):
        return params.as_dict()


def at_bound(x, names, tol=0.02) -> list[str]:
    """Parameters whose squashed value is within ``tol`` of a bound (tanh(v) beyond 1 - 2 tol)."""
    return [n for n, v in zip(names, x) if abs(math.tanh(v)) > 1.0 - 2.0 * tol]


# ---- evaluation in parallel -----------------------------------------------------------------
def _episode(job):
    kind, params, year, doy, seed, weights, smoke = job
    arm = registry.get("rules_default")
    env = make_env(arm, seed, smoke, weights=weights, split="val")
    env.unwrapped.years = (year,)
    c = classical("pid" if kind == "pid" else "rules", env, gains=params if kind == "pid" else None,
                  setpoints=params if kind == "rules" else None)
    return run_episode(env, c.act, c.reset, year, doy, seed, weights)


def evaluate_many(space, params_list, weights, pool, split="tune"):
    scen = scenarios(split)
    jobs = [(space.kind, p, y, d, s, weights, split == "smoke") for p in params_list for y, d, s in scen]
    eps = list(pool.map(_episode, jobs, chunksize=1)) if pool else [_episode(j) for j in jobs]
    n = len(scen)
    return [summarise(eps[i * n:(i + 1) * n], weights) for i in range(len(params_list))]


def fitness(res) -> float:
    lost = sum(not e["survived"] for e in res["episodes"])
    return res["score"] - LOSS_PENALTY * lost


def cma_es(f_batch, x0, sigma=0.5, generations=GENERATIONS, seed=0, log=print):
    """Minimal CMA-ES (Hansen's purecma: rank-mu + rank-one, CSA), maximising f."""
    rng = np.random.default_rng(seed)
    n = len(x0)
    lam = 4 + int(3 * math.log(n))
    mu = lam // 2
    w = np.log(mu + 0.5) - np.log(np.arange(1, mu + 1))
    w /= w.sum()
    mueff = 1 / np.sum(w ** 2)
    cc, cs = (4 + mueff / n) / (n + 4 + 2 * mueff / n), (mueff + 2) / (n + mueff + 5)
    c1 = 2 / ((n + 1.3) ** 2 + mueff)
    cmu = min(1 - c1, 2 * (mueff - 2 + 1 / mueff) / ((n + 2) ** 2 + mueff))
    damps = 1 + 2 * max(0, math.sqrt((mueff - 1) / (n + 1)) - 1) + cs
    chin = math.sqrt(n) * (1 - 1 / (4 * n) + 1 / (21 * n * n))
    m, pc, ps, C = np.array(x0, float), np.zeros(n), np.zeros(n), np.eye(n)
    history, best = [], (-np.inf, m.copy())
    for gen in range(generations):
        D2, B = np.linalg.eigh(C)
        D = np.sqrt(np.maximum(D2, 1e-20))
        z = rng.standard_normal((lam, n))
        y = z @ np.diag(D) @ B.T
        X = m + sigma * y
        fit = np.array(f_batch(X))
        order = np.argsort(-fit)
        if fit[order[0]] > best[0]:
            best = (float(fit[order[0]]), X[order[0]].copy())
        yw = w @ y[order[:mu]]
        m = m + sigma * yw
        invsqrtC = B @ np.diag(1 / D) @ B.T
        ps = (1 - cs) * ps + math.sqrt(cs * (2 - cs) * mueff) * invsqrtC @ yw
        hsig = np.linalg.norm(ps) / math.sqrt(1 - (1 - cs) ** (2 * (gen + 1))) / chin < 1.4 + 2 / (n + 1)
        pc = (1 - cc) * pc + hsig * math.sqrt(cc * (2 - cc) * mueff) * yw
        C = ((1 - c1 - cmu) * C + c1 * (np.outer(pc, pc) + (1 - hsig) * cc * (2 - cc) * C)
             + cmu * (y[order[:mu]].T * w) @ y[order[:mu]])
        sigma *= math.exp((cs / damps) * (np.linalg.norm(ps) / chin - 1))
        history.append({"generation": gen, "best": float(fit[order[0]]), "median": float(np.median(fit)),
                        "sigma": float(sigma), "lambda": lam})
        log(f"  CMA-ES gen {gen:2d}: best {fit[order[0]]:.3f}  median {np.median(fit):.3f}  sigma {sigma:.3f}")
    return best, history


def tune(space, x0, weights, jobs=4, generations=GENERATIONS, restarts=RESTARTS, smoke=False, log=print) -> dict:
    """CMA-ES restarts on the tune scenarios; keep the restart that is best on validation."""
    if smoke:
        generations, restarts = 1, 1
    runs = []
    with ProcessPoolExecutor(jobs) if jobs > 1 else _NoPool() as pool:
        pool = pool if jobs > 1 else None

        def f(X):
            return [fitness(r) for r in evaluate_many(space, [space.decode(x) for x in X], weights, pool,
                                                      "smoke" if smoke else "tune")]
        start = evaluate_many(space, [space.decode(x0)], weights, pool, "smoke" if smoke else "tune")[0]
        for r in range(restarts):
            log(f"restart {r}")
            (best_f, best_x), hist = cma_es(f, x0 if r == 0 else x0 + np.random.default_rng(r).normal(0, 0.5, len(x0)),
                                            generations=generations, seed=r, log=log)
            params = space.decode(best_x)
            val = evaluate_many(space, [params], weights, pool, "smoke" if smoke else "val")[0]
            runs.append({"restart": r, "tune_fitness": best_f, "x": best_x.tolist(), "params": space.as_dict(params),
                         "at_bound": at_bound(best_x, space.names), "val_score": val["score"],
                         "val_feasible": val["feasible"], "val": _strip(val), "history": hist})
            log(f"  restart {r}: tune {best_f:.3f}  val {val['score']:.3f}  feasible {val['feasible']}  "
                f"at bound {runs[-1]['at_bound']}")
    best = max(runs, key=lambda r: (r["val_feasible"], r["val_score"]))
    return {"kind": space.kind, "weights": list(map(float, weights)), "start_tune_score": start["score"],
            "chosen_restart": best["restart"], "params": best["params"], "val": best["val"],
            "at_bound": best["at_bound"], "restarts": runs, "generations": generations,
            "evaluations": sum(len(r["history"]) * r["history"][0]["lambda"] for r in runs)}


def _strip(summary):
    return {k: v for k, v in summary.items() if k != "episodes"} | {
        "episodes": [{k: e[k] for k in ("year", "start_doy", "seed", "score", "survived", "yield_g", "quality",
                                        "energy_kwh", "resource_units")} for e in summary["episodes"]]}


class _NoPool:
    def __enter__(self):
        return None

    def __exit__(self, *a):
        return False
