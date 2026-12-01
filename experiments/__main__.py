"""Command line for the study. Run from the project root.

  Stage 1: reward selection (run once)
    python -m experiments run front                       15 fixed-weight runs, one per preference
    python -m experiments run front --shard 1/4           ... split over 4 parallel processes
    python -m experiments run rules_grid --jobs 4         tuned-rules front
    python -m experiments select-reward                   -> results/reward/selected.json (w*)
    python -m experiments run validate_wstar              check: w* reproduces on new seeds (1, 2)

  Stage 2: benchmark (everything trained and scored with w*)
    python -m experiments plan --stage benchmark --workers alice bob gpu1
    python -m experiments worker --assignee alice         (or --shard 2/3)
    python -m experiments status
    python -m experiments aggregate

  Utilities
    python -m experiments list | calibrate | smoke | speedtest
"""
from __future__ import annotations

import argparse
import json
import os
import sys

# Cap BLAS/torch threads per process (default 2) so several runs side by side don't oversubscribe
# the CPU. The small nets gain little from more threads; override with HYDRO_THREADS=n.
_THREADS = os.environ.get("HYDRO_THREADS", "2")
for _var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_var, _THREADS)
import torch  # noqa: E402
torch.set_num_threads(int(_THREADS))
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiments import distribute, registry  # noqa: E402
from experiments.runner import RESULTS, SMOKE_RESULTS, run_many, select_reward  # noqa: E402


def cmd_list(args):
    for stage in registry.STAGES:
        print(f"\n== stage: {stage}")
        for arm in registry.select(stage=stage):
            est = distribute.estimate_hours(arm)
            seeds = len(arm.seeds) if arm.learns else 1
            print(f"  [{arm.group}] {arm.name:20s} ~{est:5.1f} h/seed x{seeds}  {arm.description}")


def cmd_calibrate(args):
    """Rule controller's per-cycle objectives on the evaluation scenarios -> objectives.SCALE."""
    from hydroponics_env.objectives import DEFAULT_WEIGHTS, NAMES
    from experiments.evaluate import evaluate_point
    for name in ("rule_based", "do_nothing"):
        res = evaluate_point(registry.get(name), DEFAULT_WEIGHTS, smoke=args.smoke)
        o = res["objectives"]
        print(f"{name:12s} feasible={res['feasible']}  " + "  ".join(f"{k}={o[k]:.2f}" for k in NAMES))
        if name == "rule_based":
            print(f"  -> objectives.SCALE = [{o['yield_g']:.0f}, 0.3, {o['energy_kwh']:.2f}, "
                  f"{o['resource_units']:.1f}]   (quality scale = one market-grade band)")


def cmd_run(args):
    tasks = []
    for name in registry.expand(args.arms):
        arm = registry.get(name)
        seeds = args.seeds if (args.seeds and arm.learns) else arm.seeds
        tasks += [(name, s) for s in seeds]
    if args.shard:
        i, n = (int(x) for x in args.shard.split("/"))
        tasks = tasks[i - 1::n]
    failures = run_many(tasks, smoke=args.smoke, timesteps=args.timesteps, force=args.force, jobs=args.jobs)
    return 1 if failures else 0


def cmd_select_reward(args):
    root = SMOKE_RESULTS if args.smoke else RESULTS
    s = select_reward(root, q_floor=args.q_floor, arm=args.arm)
    print(f"w* = {[round(x, 3) for x in s['weights']]}  ({s['reason']})")
    print("operating point:", {k: round(v, 2) for k, v in s["operating_point"].items()},
          f"mean gain over default rules {s['mean_gain_over_default_rules']:+.3f}")
    print("w* in physical units:", {k: round(v, 3) for k, v in s["exchange_rates"].items()})
    print(f"chosen run {s['chosen_arm']}; hypervolume RL front {s['hypervolume_rl']:.3f} "
          f"vs tuned rules {s['hypervolume_rules_grid']:.3f}")
    print(f"wrote {root / 'reward' / 'selected.json'} and front plots")


def cmd_smoke(args):
    """Whole pipeline with a tiny budget in results/smoke: reward stage, selection, benchmark."""
    from experiments.aggregate import aggregate
    from experiments.preference import SMOKE_FRONT
    t0 = time.time()
    first = [(registry.FRONT_ARMS[k].name, 0) for k in SMOKE_FRONT] + [("rules_grid", 0)]
    rest = [("validate_wstar", 1)] + [(a.name, a.seeds[0]) for a in registry.select(stage="benchmark")]
    failures = run_many(first, smoke=True, force=True)
    if failures:
        rest = []
    else:
        cmd_select_reward(argparse.Namespace(smoke=True, q_floor=None, arm=None))
        failures += run_many(rest, smoke=True, force=True)
    n = len(first) + len(rest)
    print(f"\nSmoke: {n - len(failures)}/{n} arms passed in {time.time() - t0:.0f}s")
    for f in failures:
        print("  FAILED", f)
    if not failures:
        print(aggregate(SMOKE_RESULTS))
    return 1 if failures else 0


def cmd_plan(args):
    arms = registry.select(args.arms or None, stage=args.stage, groups=args.groups)
    tasks = distribute.build_tasks(arms, args.seeds, args.timesteps)
    tasks, load = distribute.assign(tasks, args.workers, by_group=args.by_group)
    distribute.write_manifest(tasks, Path(args.manifest))
    print(f"{len(tasks)} tasks -> {args.manifest}")
    for w, h in load.items():
        mine = [t for t in tasks if t["assignee"] == w]
        print(f"  {w:10s} {len(mine):3d} tasks  ~{h:6.1f} h  groups {','.join(sorted({t['group'] for t in mine}))}")


def cmd_worker(args):
    tasks = distribute.read_manifest(Path(args.manifest))
    if args.shard:
        i, n = (int(x) for x in args.shard.split("/"))
        mine = distribute.shard(tasks, i, n)
    else:
        mine = [t for t in tasks if t["assignee"] == args.assignee]
    if not mine:
        print("No tasks for this worker.")
        return 1
    print(f"{len(mine)} tasks, ~{sum(t['est_hours'] for t in mine):.1f} h estimated")
    failures = run_many([(t["arm"], t["seed"]) for t in mine], timesteps=args.timesteps, jobs=args.jobs)
    return 1 if failures else 0


def cmd_status(args):
    tasks = distribute.status(distribute.read_manifest(Path(args.manifest)))
    for w in sorted({t["assignee"] for t in tasks}):
        mine = [t for t in tasks if t["assignee"] == w]
        left = sum(t["est_hours"] for t in mine if not t["done"])
        print(f"{w:10s} {sum(t['done'] for t in mine):3d}/{len(mine)} done, ~{left:.1f} h left")


def cmd_speedtest(args):
    """Train each agent/policy kind briefly at full size and record env steps/s."""
    from hydroponics_env.objectives import DEFAULT_WEIGHTS
    from experiments.agents import build_model, make_training_env
    kinds = {"ppo/mlp": "ppo_mlp", "ppo/graph": "graph", "rppo/mlp": "rppo_lstm", "sac/mlp": "sac_threshold"}
    path = SMOKE_RESULTS / "fps.json"
    fps = json.loads(path.read_text()) if path.exists() else {}
    for k, name in kinds.items():
        if args.kinds and k not in args.kinds:
            continue
        arm = registry.get(name)
        env = make_training_env(arm, 0, False, SMOKE_RESULTS / "_speedtest" / name, weights=DEFAULT_WEIGHTS)
        model = build_model(arm, env, 0, smoke=False)
        steps = args.steps
        if arm.agent == "sac":
            model.learning_starts = 256  # measure with gradient updates, not the random warm-up
            steps = max(args.steps // 4, 1024)
        t = time.time()
        model.learn(total_timesteps=steps)
        fps[k] = round(steps / (time.time() - t))
        env.close()
        print(f"{k:10s} {fps[k]:6d} steps/s")
    SMOKE_RESULTS.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(fps, indent=2))


def cmd_pid_tune(args):
    from experiments.pid import tune
    from experiments.runner import load_selected
    rec = tune(load_selected(RESULTS)["weights"], jobs=args.jobs, generations=args.generations)
    print(f"PID w* score on training years: default {rec['score_default']:.3f}  SIMC {rec['score_simc']:.3f}  "
          f"tuned {rec['score_tuned']:.3f}")


def cmd_paper(args):
    from experiments.paper import main as paper
    paper(force=args.force)


def cmd_aggregate(args):
    from experiments.aggregate import aggregate
    print(aggregate(Path(args.root)))


def main(argv=None):
    p = argparse.ArgumentParser(prog="python -m experiments", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    manifest_default = str(RESULTS / "manifest.csv")

    sub.add_parser("list").set_defaults(fn=cmd_list)

    s = sub.add_parser("calibrate")
    s.add_argument("--smoke", action="store_true")
    s.set_defaults(fn=cmd_calibrate)

    s = sub.add_parser("run")
    s.add_argument("arms", nargs="+")
    s.add_argument("--seeds", nargs="+", type=int, help="default: the arm's own seeds")
    s.add_argument("--timesteps", type=int)
    s.add_argument("--smoke", action="store_true")
    s.add_argument("--force", action="store_true")
    s.add_argument("--jobs", type=int, default=1, help="parallel processes for rules_grid")
    s.add_argument("--shard", help="i/n: run every n-th task starting at i (parallel terminals)")
    s.set_defaults(fn=cmd_run)

    s = sub.add_parser("select-reward")
    s.add_argument("--q-floor", type=float, help="minimum quality (default: default rules' quality)")
    s.add_argument("--arm", help="choose this front_NN run instead of the selection rule (reason is recorded)")
    s.add_argument("--smoke", action="store_true")
    s.set_defaults(fn=cmd_select_reward)

    sub.add_parser("smoke").set_defaults(fn=cmd_smoke)

    s = sub.add_parser("plan")
    s.add_argument("--workers", nargs="+", required=True)
    s.add_argument("--stage", choices=registry.STAGES, default="benchmark")
    s.add_argument("--arms", nargs="*")
    s.add_argument("--groups", nargs="*")
    s.add_argument("--seeds", nargs="+", type=int)
    s.add_argument("--timesteps", type=int)
    s.add_argument("--by-group", action="store_true", help="keep each group on one worker")
    s.add_argument("--manifest", default=manifest_default)
    s.set_defaults(fn=cmd_plan)

    s = sub.add_parser("worker")
    g = s.add_mutually_exclusive_group(required=True)
    g.add_argument("--assignee")
    g.add_argument("--shard", help="i/n, e.g. 2/3")
    s.add_argument("--manifest", default=manifest_default)
    s.add_argument("--timesteps", type=int)
    s.add_argument("--jobs", type=int, default=1)
    s.set_defaults(fn=cmd_worker)

    s = sub.add_parser("status")
    s.add_argument("--manifest", default=manifest_default)
    s.set_defaults(fn=cmd_status)

    s = sub.add_parser("speedtest")
    s.add_argument("--steps", type=int, default=4096)
    s.add_argument("--kinds", nargs="*")
    s.set_defaults(fn=cmd_speedtest)

    s = sub.add_parser("pid-tune", help="identify, SIMC-tune and CMA-ES-refine the PID baseline")
    s.add_argument("--jobs", type=int, default=6)
    s.add_argument("--generations", type=int, default=25)
    s.set_defaults(fn=cmd_pid_tune)

    s = sub.add_parser("paper", help="paper figures -> results/paper/")
    s.add_argument("--force", action="store_true", help="redo the interpretability rollouts")
    s.set_defaults(fn=cmd_paper)

    s = sub.add_parser("aggregate")
    s.add_argument("--root", default=str(RESULTS))
    s.set_defaults(fn=cmd_aggregate)

    args = p.parse_args(argv)
    return args.fn(args) or 0


if __name__ == "__main__":
    sys.exit(main())
