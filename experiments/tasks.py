"""Every unit of work in the study is a task: a verb with arguments.

A task writes its outputs under ``out_dir(task)`` and finishes by writing
``done.json`` (with the version record); a task whose done.json exists is
skipped. Tasks are what the outsourcing parts list, so anything (a training
seed, a front point, a stress family, a sensitivity shard) can run anywhere.

  verb          args                       output folder
  calibrate     -                          results/s0/calibrate
  g0            -                          results/s0/g0
  morris        shard, shards              results/s0/morris/shard_<i>
  identify      -                          results/s1/identify
  front         k                          results/s1/front/k<NN>
  tune_rules    -                          results/s1/tune_rules
  baseline      arm                        results/s1/<arm>
  train         arm, seed[, timesteps]     results/<stage>/<arm>/seed_<n>
  stress        arm, seed, family          results/s4/<arm>/seed_<n>/<family>
  mpc           shard, shards              results/s6/mpc/shard_<i>

Local steps between stages (cheap, deterministic) freeze inputs into frozen/:
``freeze scale`` / ``freeze pid_simc`` / ``select-w`` / ``freeze rules_tuned`` /
``select-hyper`` (G2: hyperparameters + power analysis); ``gate g1`` checks the pilot.
The graph sources are derived by ``python -m experiments graphs ...`` (experiments/graph_sources.py).
"""
from __future__ import annotations

import json
import platform
import time
from pathlib import Path

import numpy as np

from hydroponics_env import EnvConfig
from hydroponics_env.objectives import DEFAULT_WEIGHTS, NAMES, QUALITY_SCALE, WSTAR_IS_FROZEN

from . import registry, version
from .evaluate import classical, evaluate

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
SMOKE_RESULTS = RESULTS / "smoke"
FROZEN = ROOT / "frozen"
SMOKE_TIMESTEPS = 256


# ---- bookkeeping ---------------------------------------------------------------------------
def out_dir(task: dict, smoke: bool = False) -> Path:
    root = SMOKE_RESULTS if smoke else RESULTS
    v, a = task["verb"], task.get("args", {})
    if v in ("calibrate", "g0"):
        return root / "s0" / v
    if v == "morris":
        return root / "s0" / "morris" / f"shard_{a['shard']}"
    if v == "identify":
        return root / "s1" / "identify"
    if v == "front":
        return root / "s1" / "front" / f"k{int(a['k']):02d}"
    if v == "tune_rules":
        return root / "s1" / "tune_rules"
    if v == "baseline":
        return root / "s1" / a["arm"]
    if v == "train":
        return root / registry.get(a["arm"]).stage / a["arm"] / f"seed_{a['seed']}"
    if v == "stress":
        return root / "s4" / a["arm"] / f"seed_{a.get('seed', 0)}" / a["family"]
    if v == "mpc":
        return root / "s6" / "mpc" / f"shard_{a['shard']}"
    raise ValueError(f"unknown verb {v!r}")


def task_id(task: dict) -> str:
    a = task.get("args", {})
    return task["verb"] + "".join(f"__{k}={a[k]}" for k in sorted(a))


def is_done(task, smoke=False) -> bool:
    return (out_dir(task, smoke) / "done.json").exists()


def _write(path: Path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, default=_json_default), encoding="utf-8")


def _json_default(o):
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, np.bool_):
        return bool(o)
    raise TypeError(type(o))


def _frozen(name):
    path = FROZEN / name
    if not path.exists():
        raise FileNotFoundError(f"{path} missing: run the step that freezes it first (see RESEARCH_DESIGN.md)")
    return json.loads(path.read_text(encoding="utf-8"))


def resolve_weights(arm_or_spec, smoke=False):
    w = arm_or_spec.weights if hasattr(arm_or_spec, "weights") else arm_or_spec
    if isinstance(w, str):
        if w == registry.SELECTED:
            if not WSTAR_IS_FROZEN and not smoke:
                raise FileNotFoundError("frozen/wstar.json missing: run the PID front and `select-w` first")
            return np.array(DEFAULT_WEIGHTS)
        if w.startswith("alt"):
            return np.array(_frozen("wstar.json")["alternatives"][w])
    return np.asarray(w, dtype=float)


def run(task: dict, smoke: bool = False, force: bool = False, jobs: int = 4) -> dict:
    out = out_dir(task, smoke)
    done = out / "done.json"
    if done.exists() and not force:
        print(f"[skip] {task_id(task)}: done")
        return json.loads(done.read_text(encoding="utf-8"))
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    fn = VERBS[task["verb"]]
    result = fn(out=out, smoke=smoke, jobs=jobs, **task.get("args", {}))
    record = {"task": task, "smoke": smoke, "host": platform.node(), "seconds": time.time() - t0,
              "version": version.record(), **result}
    _write(done, record)
    print(f"[done] {task_id(task)} in {record['seconds']:.0f}s -> {done}")
    return record


# ---- s0 ---------------------------------------------------------------------------------------
def v_calibrate(out, smoke, jobs, **_):
    """SCALE = the default rules' mean per-cycle result on the training years, nominal physics."""
    cfg = EnvConfig()
    cfg.sim.domain_randomization = False
    arm = registry.get("rules_default")
    res = evaluate(arm, DEFAULT_WEIGHTS, "train", smoke=smoke, config=cfg,
                   controller_fn=lambda env: classical("rules", env))
    o = res["objectives"]
    scale = [o["yield_g"], QUALITY_SCALE, o["energy_kwh"], o["resource_units"]]
    return {"scale": scale, "objectives": o, "feasible": res["feasible"], "summary": _slim(res)}


def v_g0(out, smoke, jobs, **_):
    from .g0 import run_checks
    return run_checks(out, smoke=smoke, jobs=jobs)


def v_morris(out, smoke, jobs, shard=1, shards=1, **_):
    from .sensitivity import morris_shard
    return morris_shard(int(shard), int(shards), smoke=smoke)


# ---- s1 ---------------------------------------------------------------------------------------
def v_identify(out, smoke, jobs, **_):
    from .pid import identify, report, simc
    ident = identify(smoke=smoke)
    gains, table = simc(ident)
    (out / "pid_identification.md").write_text(report(ident, table, gains), encoding="utf-8")
    return {"identification": ident, "simc": table, "gains_simc": gains.as_dict()}


def _pid_simc():
    from controllers import PIDGains
    path = FROZEN / "pid_simc.json"
    return PIDGains(**json.loads(path.read_text(encoding="utf-8"))["gains"]) if path.exists() else PIDGains()


def v_front(out, smoke, jobs, k, **_):
    """One PID front point: CMA-ES at preference k on the tune scenarios, scored on validation."""
    from .preference import EVAL_PREFERENCES
    from .tuning import PIDSpace, tune
    if not smoke:
        _frozen("scale.json")
        _frozen("pid_simc.json")
    w = EVAL_PREFERENCES[int(k)]
    base = _pid_simc()
    space = PIDSpace(base)
    res = tune(space, space.encode(base), w, jobs=jobs, smoke=smoke)
    return {"k": int(k), **res}


def v_tune_rules(out, smoke, jobs, **_):
    from controllers import RuleSetpoints
    from .tuning import RuleSpace, tune
    w = resolve_weights(registry.SELECTED, smoke)
    space = RuleSpace()
    return tune(space, space.encode(RuleSetpoints()), w, jobs=jobs, smoke=smoke)


def baseline_controller(arm, smoke=False):
    """controller_fn(env) for a classical arm (frozen tuned parameters where needed; defaults in smoke mode)."""
    from controllers import PIDGains, RuleSetpoints
    c = arm.controller
    if smoke and c in ("rules_tuned", "pid_simc", "pid_tuned", "pid_alt1", "pid_alt2"):
        name = "rules_tuned.json" if c == "rules_tuned" else f"{c}.json"
        if not (FROZEN / name).exists():
            return (lambda env: classical("rules", env)) if c == "rules_tuned" else                 (lambda env: classical("pid", env, gains=PIDGains()))
    if c == "do_nothing":
        return lambda env: classical("do_nothing", env)
    if c == "privileged":
        return lambda env: classical("privileged", env)
    if c == "rules_default":
        return lambda env: classical("rules", env)
    if c == "rules_tuned":
        sp = RuleSetpoints(**_frozen("rules_tuned.json")["setpoints"])
        return lambda env: classical("rules", env, setpoints=sp)
    if c in ("pid_simc", "pid_tuned", "pid_alt1", "pid_alt2"):
        g = PIDGains(**_frozen(f"{c}.json")["gains"])
        return lambda env: classical("pid", env, gains=g)
    raise ValueError(c)


def v_baseline(out, smoke, jobs, arm, splits=("val", "test", "hot"), **_):
    a = registry.get(arm)
    w = resolve_weights(a, smoke)
    cfg = None
    if a.dt_minutes:
        cfg = EnvConfig()
        cfg.sim.dt_minutes = a.dt_minutes
    ctrl = baseline_controller(a, smoke)
    res = {}
    for split in (("smoke",) if smoke else splits):
        res[split] = evaluate(a, w, split, smoke=smoke, controller_fn=ctrl, config=cfg)
        print(f"  {arm} {split}: score {res[split]['score']:.3f} feasible {res[split]['feasible']}")
    return {"arm": arm, "weights": list(map(float, w)), "results": res}


# ---- learners ----------------------------------------------------------------------------------
def _checkpoint_marks(steps, smoke):
    if smoke:
        return [steps // 2]
    return list(range(registry.CHECKPOINT_EVERY, steps, registry.CHECKPOINT_EVERY))


def _checkpoint_callback(marks, folder):
    from stable_baselines3.common.callbacks import BaseCallback

    class Checkpoints(BaseCallback):
        def __init__(self):
            super().__init__()
            self.todo = sorted(marks)

        def _on_step(self):
            while self.todo and self.num_timesteps >= self.todo[0]:
                folder.mkdir(parents=True, exist_ok=True)
                self.model.save(str(folder / f"step_{self.todo.pop(0)}"))
            return True

    return Checkpoints()


def _slim(summary):
    return {k: v for k, v in summary.items() if k != "episodes"}


def v_train(out, smoke, jobs, arm, seed, timesteps=None, **_):
    from .agents import PolicyActor, build_model, count_parameters, hyper, load_model, make_training_env, to_cpu
    a = registry.get(arm)
    seed = int(seed)
    w = resolve_weights(a, smoke)
    steps = SMOKE_TIMESTEPS if smoke else int(timesteps or a.timesteps)
    t0 = time.time()
    if a.rarl:
        from .rarl import train_rarl
        model, extra = train_rarl(a, seed, steps, w, out, smoke, _checkpoint_marks(steps, smoke))
    else:
        env = make_training_env(a, seed, smoke, out / "monitor", weights=w)
        model = build_model(a, env, seed, smoke, tb_log=None)
        marks = _checkpoint_marks(steps, smoke)
        model.learn(total_timesteps=steps, progress_bar=False, callback=_checkpoint_callback(marks, out / "ckpt"))
        env.close()
        extra = {}
    model.save(str(out / "model_final"))
    train_s = time.time() - t0
    params = count_parameters(model)

    # validation curve over checkpoints; the model is the best one on validation
    curve = []
    for m in _checkpoint_marks(steps, smoke) + [steps]:
        mdl = to_cpu(model) if m == steps else load_model(a, out / "ckpt" / f"step_{m}.zip")
        p = evaluate(a, w, "val", smoke=smoke, actor=PolicyActor(a, mdl))
        curve.append({"steps": m, "score": p["score"], "feasible": p["feasible"],
                      "crop_loss_rate": p["crop_loss_rate"], "objectives": p["objectives"],
                      "relay_switches_per_day": p["mean"]["relay_switches_per_day"],
                      "shield_blocks_per_day": p["mean"]["shield_blocks_per_day"]})
        print(f"  {arm} seed {seed} @ {m:>8d}: val {p['score']:.3f} feasible {p['feasible']}")
    best = max(curve, key=lambda c: (c["feasible"], c["score"]))
    best_model = to_cpu(model) if best["steps"] == steps else load_model(a, out / "ckpt" / f"step_{best['steps']}.zip")
    best_model.save(str(out / "model_best"))
    record = {"arm": arm, "seed": seed, "stage": a.stage, "timesteps": steps, "weights": list(map(float, w)),
              "hyper": hyper(a), "parameters": params, "train_seconds": train_s, "train_fps": steps / train_s,
              "curve": curve, "best_steps": best["steps"],
              "val_auc": float(np.mean([c["score"] for c in curve])),
              "infeasible_checkpoints": int(sum(not c["feasible"] for c in curve)), **extra}
    if a.stage in ("s3", "s5"):
        final = to_cpu(model)
        for split in (("smoke",) if smoke else ("test", "hot")):
            record[f"{split}_best"] = evaluate(a, w, split, smoke=smoke, actor=PolicyActor(a, best_model))
            record[f"{split}_final"] = _slim(evaluate(a, w, split, smoke=smoke, actor=PolicyActor(a, final)))
            print(f"  {arm} seed {seed} {split}: best {record[f'{split}_best']['score']:.3f}  "
                  f"final {record[f'{split}_final']['score']:.3f}")
    return record


def v_stress(out, smoke, jobs, arm, family, seed=0, **_):
    from .stress import run_family
    return run_family(arm, int(seed), family, smoke=smoke)


def v_mpc(out, smoke, jobs, shard=1, shards=1, **_):
    from .mpc import run_shard
    return run_shard(int(shard), int(shards), smoke=smoke)


VERBS = {"calibrate": v_calibrate, "g0": v_g0, "morris": v_morris, "identify": v_identify, "front": v_front,
         "tune_rules": v_tune_rules, "baseline": v_baseline, "train": v_train, "stress": v_stress, "mpc": v_mpc}


# ---- local freezing steps ------------------------------------------------------------------------
def _done(task, smoke=False):
    path = out_dir(task, smoke) / "done.json"
    if not path.exists():
        raise FileNotFoundError(f"{path} missing: run task {task_id(task)} first")
    return json.loads(path.read_text(encoding="utf-8"))


def _freeze(name, obj):
    FROZEN.mkdir(exist_ok=True)
    _write(FROZEN / name, obj)
    print(f"froze {FROZEN / name}")


def freeze(what: str, smoke: bool = False):
    if what == "scale":
        r = _done({"verb": "calibrate"}, smoke)
        _freeze("scale.json", {"scale": r["scale"], "names": list(NAMES), "source": "calibrate (default rules, "
                               "training years 2019-2021, nominal physics)", "objectives": r["objectives"]})
    elif what == "pid_simc":
        r = _done({"verb": "identify"}, smoke)
        _freeze("pid_simc.json", {"gains": r["gains_simc"], "source": "identify (SIMC)"})
    elif what == "rules_tuned":
        r = _done({"verb": "tune_rules"}, smoke)
        _freeze("rules_tuned.json", {"setpoints": r["params"], "val_score": r["val"]["score"],
                                     "at_bound": r["at_bound"], "source": "tune_rules (CMA-ES at w*)"})
    else:
        raise ValueError(what)


def select_w(smoke: bool = False) -> dict:
    """w* from the PID front (validation year): quality first, then a Pareto gain over the default rules."""
    from . import pareto
    from .preference import EVAL_PREFERENCES
    pts = []
    for k in range(len(EVAL_PREFERENCES)):
        task = {"verb": "front", "args": {"k": k}}
        if not is_done(task, smoke):
            continue
        r = _done(task, smoke)
        v = r["val"]
        pts.append({"k": k, "weights": r["weights"], "objectives": v["objectives"], "feasible": v["feasible"],
                    "survival": 1.0 - v["crop_loss_rate"], "gains": r["params"], "val_score": v["score"]})
    if not pts:
        raise FileNotFoundError("no finished front points")
    base = _done({"verb": "baseline", "args": {"arm": "rules_default"}}, smoke)["results"]
    default = base["smoke" if smoke else "val"]["objectives"]
    idx, reason = pareto.select_operating_point(pts, default["quality"], default)
    chosen = pts[idx]
    others = [p for p in pts if p["k"] != chosen["k"]]
    alt_k = [k for k in (4, 1, 5) if k != chosen["k"]][:2]               # balanced, quality-emphasis, yield+quality
    alternatives = {f"alt{i + 1}": list(map(float, EVAL_PREFERENCES[k])) for i, k in enumerate(alt_k)}
    space = [pareto.to_space(p["objectives"]) for p in pts if p["feasible"]]
    rec = {"weights": chosen["weights"], "k": chosen["k"], "reason": reason, "operating_point": chosen["objectives"],
           "default_rules_val": default, "alternatives": alternatives, "alternative_k": alt_k,
           "hypervolume_pid_front": pareto.hypervolume(np.array(space)) if space else 0.0,
           "front": [{k: p[k] for k in ("k", "weights", "objectives", "feasible", "val_score")} for p in pts],
           "n_front_points": len(pts), "missing": len(EVAL_PREFERENCES) - len(pts)}
    _freeze("wstar.json", rec)
    _freeze("pid_tuned.json", {"gains": chosen["gains"], "k": chosen["k"], "source": "PID front point at w*"})
    for i, k in enumerate(alt_k):
        p = next((q for q in pts if q["k"] == k), None)
        if p:
            _freeze(f"pid_alt{i + 1}.json", {"gains": p["gains"], "k": k, "weights": p["weights"]})
    print(f"w* = {np.round(chosen['weights'], 3).tolist()} (front point k={chosen['k']}): {reason}")
    _ = others
    return rec


# ---- gate G1 (pilot stability) ------------------------------------------------------------------
G1_RESIDUAL = ("pilot_mlp_residual", "pilot_gat_mechanism", "pilot_gat_complete")
G1_ALL = G1_RESIDUAL + ("pilot_ppo_mlp",)
G1_AFTER = 500_000


def _rules_default_val(smoke=False) -> float:
    """The default rules on the validation year at the placeholder preference (cached)."""
    path = (SMOKE_RESULTS if smoke else RESULTS) / "s0" / "g1_rules_default.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))["score"]
    w = np.array(registry.PLACEHOLDER_W)
    r = evaluate(registry.get("rules_default"), w, "val", smoke=smoke, controller_fn=lambda env: classical("rules", env))
    _write(path, {"score": r["score"], "objectives": r["objectives"], "crop_loss_rate": r["crop_loss_rate"]})
    return r["score"]


def gate_g1(smoke: bool = False) -> bool:
    """G1 (RESEARCH_DESIGN.md §8): residual pilots beat the default rules on validation at their best
    checkpoint with no crop loss there; no pilot loses crops at two consecutive checkpoints after 500k."""
    base = _rules_default_val(smoke)
    rows, ok = [], True
    for name in G1_ALL:
        t = {"verb": "train", "args": {"arm": name, "seed": 0}}
        if not is_done(t, smoke):
            rows.append({"arm": name, "status": "missing"})
            ok = False
            continue
        r = _done(t, smoke)
        curve = r["curve"]
        best = max(curve, key=lambda c: (c["feasible"], c["score"]))
        late = [c["crop_loss_rate"] > 0 for c in curve if c["steps"] > (0 if smoke else G1_AFTER)]
        streak = any(a and b for a, b in zip(late, late[1:]))
        row = {"arm": name, "best_steps": best["steps"], "best_score": best["score"],
               "best_crop_loss": best["crop_loss_rate"], "late_loss_streak": streak,
               "collapse_checkpoints": int(sum(c["crop_loss_rate"] > 0 for c in curve)),
               "train_hours": r["train_seconds"] / 3600.0}
        passed = not streak
        if name in G1_RESIDUAL:
            passed = passed and best["score"] > base and best["crop_loss_rate"] == 0
        row["pass"] = bool(passed)
        ok = ok and passed
        rows.append(row)
    rec = {"pass": bool(ok), "rules_default_val": base, "arms": rows}
    _write((SMOKE_RESULTS if smoke else RESULTS) / "s0" / "g1.json", rec)
    print(f"G1 {'PASSED' if ok else 'FAILED'} (default rules on validation: {base:.3f})")
    for r in rows:
        print("  ", r)
    return ok


# ---- Stage 2 selection and the power analysis (gate G2) ------------------------------------------------
ALPHA, POWER, N_PRIMARY = 0.05, 0.8, 5
DELTA_H = 0.05                    # smallest effect worth detecting for H1-H3 (normalised score)
DELTA_NI_FLOOR = 0.02             # non-inferiority margin floor for H4


def _seeds_needed(sigma, delta):
    from scipy.stats import norm
    z = norm.ppf(1 - ALPHA / N_PRIMARY) + norm.ppf(POWER)
    return int(np.ceil(2 * z ** 2 * sigma ** 2 / delta ** 2))


def _mde(sigma, n):
    from scipy.stats import norm
    z = norm.ppf(1 - ALPHA / N_PRIMARY) + norm.ppf(POWER)
    return float(np.sqrt(2 * z ** 2 * sigma ** 2 / n))


def select_hyper(smoke: bool = False) -> dict:
    """Stage 2: per learner family, the (gamma, lr) with the best mean validation AUC over the tuning seeds.

    Then the power analysis (§7.4): the seed-to-seed SD of the best validation score, pooled over every
    (learner, configuration) pair of tuning seeds, inflated by 20 %, gives n_A for the primary family;
    the non-inferiority margin delta (§7.5) is max(0.02, 25 % of the pid_tuned - rules_default gap on
    validation)."""
    res, pair_var = {}, []
    for key in registry.LEARNER_TEMPLATES:
        best = None
        for g in registry.GAMMAS:
            for lr in registry.LRS:
                name = f"tune_{key}_g{g}_lr{lr:g}"
                recs = [_done(t, smoke) for t in ({"verb": "train", "args": {"arm": name, "seed": s}}
                                                   for s in registry.TUNE_SEEDS) if is_done(t, smoke)]
                if not recs:
                    continue
                aucs = [r["val_auc"] for r in recs]
                bests = [max(c["score"] for c in r["curve"]) for r in recs]
                if len(bests) == 2:
                    pair_var.append((bests[0] - bests[1]) ** 2 / 2.0)
                if best is None or np.mean(aucs) > best[0]:
                    best = (float(np.mean(aucs)), {"gamma": g, "learning_rate": lr, "val_auc": float(np.mean(aucs)),
                                                   "n_seeds": len(aucs)})
        if best:
            res[key] = best[1]
    _freeze("hyper.json", res)

    sigma = 1.2 * float(np.sqrt(np.mean(pair_var))) if pair_var else float("nan")
    gap = None
    try:
        rd = _done({"verb": "baseline", "args": {"arm": "rules_default"}}, smoke)["results"]["val"]["score"]
        pt = _done({"verb": "baseline", "args": {"arm": "pid_tuned"}}, smoke)["results"]["val"]["score"]
        gap = float(pt - rd)
    except (FileNotFoundError, KeyError):
        pass
    delta_ni = max(DELTA_NI_FLOOR, 0.25 * gap) if gap is not None else DELTA_NI_FLOOR
    n_h = _seeds_needed(sigma, DELTA_H) if pair_var else registry.SEEDS_CAP
    n_ni = _seeds_needed(sigma, delta_ni) if pair_var else registry.SEEDS_CAP
    n_req = max(n_h, n_ni)
    n_a = int(min(registry.SEEDS_CAP, max(5, n_req)))
    power = {"n_A": n_a, "n_required": n_req, "n_H1_H3": n_h, "n_H4": n_ni, "sigma_inflated": sigma,
             "pairs": len(pair_var), "delta_H": DELTA_H, "delta_NI": delta_ni, "pid_minus_rules_val": gap,
             "alpha": ALPHA, "family_size": N_PRIMARY, "power": POWER,
             "mde_at_n_A": _mde(sigma, n_a) if pair_var else None,
             "note": "n_A capped at 10: the pre-registration states the minimum detectable effect instead"
                     if n_req > registry.SEEDS_CAP else ""}
    _freeze("power.json", power)
    return {"hyper": res, "power": power}
