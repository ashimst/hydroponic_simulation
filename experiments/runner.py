"""Run one (arm, seed) task: train, save, evaluate; and the reward-selection step.

Layout (``root`` = results/ or results/smoke/):
  <root>/<stage>/<arm>/seed_<n>/eval.json   model.zip   monitor/   tb/
  <root>/reward/selected.json               w* and the operating point it came from

Tasks are idempotent: a task whose eval.json exists is skipped unless forced.
"""
from __future__ import annotations

import json
import platform
import time
import traceback
from pathlib import Path

import numpy as np

from controllers import RuleSetpoints

from . import pareto, registry, rules_grid
from .agents import PolicyActor, build_model, make_training_env, pretrain_bc, to_cpu_for_rollouts
from .evaluate import evaluate_point

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
SMOKE_RESULTS = RESULTS / "smoke"
SMOKE_TIMESTEPS = 256


def task_dir(root: Path, arm, seed: int) -> Path:
    return Path(root) / arm.stage / arm.name / f"seed_{seed}"


def selected_path(root: Path) -> Path:
    return Path(root) / "reward" / "selected.json"


def load_selected(root: Path) -> dict:
    path = selected_path(root)
    if not path.exists():
        raise FileNotFoundError(f"{path} missing: run the reward stage and `python -m experiments "
                                f"select-reward` first")
    return json.loads(path.read_text(encoding="utf-8"))


def resolve_weights(arm, root):
    if arm.weights == registry.SELECTED:
        return np.array(load_selected(root)["weights"])
    return np.asarray(arm.weights, dtype=float)


def _write(path: Path, record: dict):
    path.write_text(json.dumps(record, indent=2), encoding="utf-8")


def run_task(name: str, seed: int, smoke: bool = False, root: Path | None = None,
             timesteps: int | None = None, force: bool = False, jobs: int = 1) -> dict:
    arm = registry.get(name)
    root = Path(root) if root else (SMOKE_RESULTS if smoke else RESULTS)
    out = task_dir(root, arm, seed)
    done = out / "eval.json"
    if done.exists() and not force:
        print(f"[skip] {name} seed {seed}: {done} exists")
        return json.loads(done.read_text(encoding="utf-8"))
    weights = resolve_weights(arm, root)
    out.mkdir(parents=True, exist_ok=True)

    steps = 0 if not arm.learns else (timesteps or (SMOKE_TIMESTEPS if smoke else arm.timesteps))
    record = {"arm": name, "stage": arm.stage, "group": arm.group, "seed": seed, "smoke": smoke,
              "timesteps": steps, "host": platform.node(), "description": arm.description,
              "train_weights": None if weights is None else list(map(float, weights))}
    t0 = time.time()

    if arm.controller == "rules_grid":
        record["points"] = rules_grid.run(weights, smoke=smoke, jobs=jobs)   # scored at "balanced"; front is weight-free
    elif arm.controller == "rules_tuned":
        grid = _load_rules_grid(root)
        best = rules_grid.best_under(grid["points"], weights)
        record["setpoints"] = best["setpoints"]
        record["points"] = [evaluate_point(arm, weights, smoke=smoke, setpoints=RuleSetpoints(**best["setpoints"]))]
    elif not arm.learns:
        record["points"] = [evaluate_point(arm, weights, smoke=smoke)]
    else:
        env = make_training_env(arm, seed, smoke, out / "monitor", weights=weights)
        model = build_model(arm, env, seed, smoke, tb_log=None if smoke else str(out / "tb"))
        if arm.bc_pretrain:
            record.update(pretrain_bc(model, arm, seed, smoke, weights=weights))
        marks = _checkpoint_marks(arm, steps, smoke)
        model.learn(total_timesteps=steps, progress_bar=False,
                    callback=_checkpoints(marks, out / "ckpt") if marks else None)
        model.save(str(out / "model"))
        env.close()
        record["train_seconds"] = time.time() - t0
        record["train_fps"] = steps / record["train_seconds"]
        to_cpu_for_rollouts(arm, model)
        record["points"] = [evaluate_point(arm, weights, smoke=smoke, actor=PolicyActor(arm, model))]
        if arm.curve:
            record["curve"] = validation_curve(arm, weights, out, marks, steps, model, smoke)
    record["seconds"] = time.time() - t0
    _write(done, record)
    _report(record)
    return record


def _checkpoint_marks(arm, steps, smoke):
    if not arm.curve:
        return []
    if smoke:
        return [steps // 2]
    return [m for m in registry.CHECKPOINTS if m < steps]


def _checkpoints(marks, folder):
    """SB3 callback: save the model the first time num_timesteps passes each mark."""
    from stable_baselines3.common.callbacks import BaseCallback

    class Checkpoints(BaseCallback):
        def __init__(self):
            super().__init__()
            self.todo = sorted(marks)

        def _on_step(self):
            while self.todo and self.num_timesteps >= self.todo[0]:
                Path(folder).mkdir(parents=True, exist_ok=True)
                self.model.save(str(Path(folder) / f"step_{self.todo.pop(0)}"))
            return True

    return Checkpoints()


def validation_curve(arm, weights, out, marks, steps, final_model, smoke):
    """Score each checkpoint and the final model on the training-year validation scenarios."""
    from .agents import load_model
    curve = []
    for m in marks + [steps]:
        model = final_model if m == steps else load_model(arm, out / "ckpt" / f"step_{m}.zip",
                                                          device="cpu" if arm.policy == "mig" else None)
        p = evaluate_point(arm, weights, smoke=smoke, actor=PolicyActor(arm, model), validation=True)
        curve.append({"steps": m, "score": p["score"], "objectives": p["objectives"], "feasible": p["feasible"]})
        print(f"  curve {arm.name}: {m:>9d} steps  score {p['score']:.3f}  Q {p['objectives']['quality']:.3f}")
    return curve


def _load_rules_grid(root):
    path = task_dir(root, registry.get("rules_grid"), 0) / "eval.json"
    if not path.exists():
        raise FileNotFoundError(f"{path} missing: run `python -m experiments run rules_grid` first")
    return json.loads(path.read_text(encoding="utf-8"))


def _report(record):
    p = max(record["points"], key=lambda p: (p["feasible"], p["score"]))
    o = p["objectives"]
    n = len(record["points"])
    print(f"[done] {record['arm']:18s} seed {record['seed']}: {n} point(s); best: yield {o['yield_g']:6.1f} g  "
          f"Q {o['quality']:.2f}  energy {o['energy_kwh']:5.2f} kWh  resources {o['resource_units']:5.1f} u  "
          f"feasible {p['feasible']}  ({record['seconds']:.0f}s)")


def run_many(tasks, smoke=False, root=None, timesteps=None, force=False, jobs=1):
    """Run a list of (name, seed); failures are logged and skipped."""
    failures = []
    for name, seed in tasks:
        try:
            run_task(name, seed, smoke=smoke, root=root, timesteps=timesteps, force=force, jobs=jobs)
        except Exception as e:  # report and continue with the next task
            failures.append((name, seed, repr(e)))
            traceback.print_exc()
    return failures


# ---- reward selection ----------------------------------------------------------------------
def collect_front(root: Path) -> dict:
    """One point per finished front_NN run (each trained at its own fixed preference)."""
    points = []
    for arm in registry.FRONT_ARMS:
        path = task_dir(root, arm, arm.seeds[0]) / "eval.json"
        if not path.exists():
            continue
        p = json.loads(path.read_text(encoding="utf-8"))["points"][0]
        points.append({"arm": arm.name, "weights": p["weights"], "objectives": p["objectives"],
                       "feasible": p["feasible"], "survival": float(p["mean"]["survived"]),
                       "quality_parts": {k: p["mean"][k] for k in ("visual", "tipburn", "bolting")}})
    if not points:
        raise FileNotFoundError(f"no front_NN results under {Path(root) / 'reward'}: "
                                f"run `python -m experiments run front` first")
    missing = len(registry.FRONT_ARMS) - len(points)
    if missing:
        print(f"warning: {missing} front run(s) not finished; selecting from {len(points)} points")
    return {"points": points}


def select_reward(root: Path, q_floor: float | None = None, arm: str | None = None) -> dict:
    root = Path(root)
    front = collect_front(root)
    grid = _load_rules_grid(root)
    default_rules = grid["points"][0]                 # rules_grid puts the defaults first
    if q_floor is None:
        q_floor = default_rules["objectives"]["quality"]
    idx, reason = pareto.select_operating_point(front["points"], q_floor, default_rules["objectives"])
    rule_pick = front["points"][idx]["arm"]
    if arm:                                  # an explicit choice overrides the selection rule (recorded)
        idx = next(i for i, p in enumerate(front["points"]) if p["arm"] == arm)
        dominated = pareto.dominates(pareto.to_space(front["points"][idx]["objectives"]),
                                     pareto.to_space(default_rules["objectives"]))
        reason = (f"chosen explicitly ({arm}); dominates the default rules on all four objectives: "
                  f"{dominated}. The selection rule would have picked {rule_pick} ({reason})")
    chosen = front["points"][idx]
    grid_space = [pareto.to_space(p["objectives"]) for p in grid["points"] if p["feasible"]]
    rl_space = [pareto.to_space(p["objectives"]) for p in front["points"] if p["feasible"]]
    selected = {
        "weights": chosen["weights"],
        "operating_point": chosen["objectives"],
        "mean_gain_over_default_rules": pareto.mean_gain(chosen["objectives"], default_rules["objectives"]),
        "q_floor": q_floor,
        "reason": reason,
        "exchange_rates": pareto.exchange_rates(chosen["weights"]),
        "chosen_arm": chosen["arm"],
        "hypervolume_rl": pareto.hypervolume(np.array(rl_space)) if rl_space else 0.0,
        "hypervolume_rules_grid": pareto.hypervolume(np.array(grid_space)) if grid_space else 0.0,
        "default_rules": default_rules["objectives"],
        "front": front["points"],
    }
    selected_path(root).write_text(json.dumps(selected, indent=2), encoding="utf-8")
    try:
        from .plots import plot_front
        plot_front(front["points"], grid["points"], idx, root / "reward")
    except Exception as e:  # plotting must never block the selection
        print(f"(front plot skipped: {e!r})")
    return selected
