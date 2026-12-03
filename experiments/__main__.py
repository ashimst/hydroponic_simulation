"""Command line for the study. Run from the project root. See RESEARCH_DESIGN.md for the stages.

  Any task (what outsourcing parts run):
    python -m experiments task calibrate
    python -m experiments task front k=3 [--jobs 4]
    python -m experiments task train arm=mlp_residual seed=0
    python -m experiments task baseline arm=pid_tuned
  Shorthand for arms:
    python -m experiments run mlp_residual gat_mechanism --seeds 0 1     (train or baseline, per arm)
  Graph sources (before Stage 2; see experiments/graph_sources.py):
    python -m experiments graphs mechanism | causal_sim | causal_data | recovery | compare
  Gates and freezing steps between stages (cheap, local):
    python -m experiments gate g1           (after the s0_pilot batch: stability gate)
    python -m experiments freeze scale | pid_simc | rules_tuned
    python -m experiments select-w          (after the PID front)  -> frozen/wstar.json, pid_tuned.json
    python -m experiments select-hyper      (after Stage 2)        -> frozen/hyper.json, power.json (gate G2)
  Outsourcing:
    python -m experiments parts <batch>     write that batch's parts into outsourcing/parts.json
  Utilities:
    python -m experiments list | status | smoke | version
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

# Cap BLAS/torch threads per process (default 2) so several runs side by side don't oversubscribe the CPU.
_THREADS = os.environ.get("HYDRO_THREADS", "2")
for _var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_var, _THREADS)
import torch  # noqa: E402
torch.set_num_threads(int(_THREADS))
from pathlib import Path  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiments import batches, registry, tasks  # noqa: E402


def _parse_args(kv):
    out = {}
    for item in kv:
        k, v = item.split("=", 1)
        try:
            out[k] = json.loads(v)
        except json.JSONDecodeError:
            out[k] = v
    return out


def cmd_task(a):
    task = {"verb": a.verb, "args": _parse_args(a.args)}
    tasks.run(task, smoke=a.smoke, force=a.force, jobs=a.jobs)


def cmd_run(a):
    failures = []
    for name in a.arms:
        arm = registry.get(name)
        if arm.learns:
            todo = [{"verb": "train", "args": {"arm": name, "seed": s, **({"timesteps": a.timesteps} if a.timesteps
                                                                           else {})}} for s in (a.seeds or arm.seeds)]
        else:
            todo = [{"verb": "baseline", "args": {"arm": name}}]
        for t in todo:
            try:
                tasks.run(t, smoke=a.smoke, force=a.force, jobs=a.jobs)
            except Exception as e:      # report and continue
                import traceback
                traceback.print_exc()
                failures.append((tasks.task_id(t), repr(e)))
    for f in failures:
        print("FAILED", f)
    return 1 if failures else 0


def cmd_freeze(a):
    tasks.freeze(a.what, smoke=a.smoke)


def cmd_select_w(a):
    tasks.select_w(smoke=a.smoke)


def cmd_select_hyper(a):
    print(json.dumps(tasks.select_hyper(smoke=a.smoke), indent=2))


def cmd_list(a):
    for stage in registry.STAGES:
        arms = registry.select(stage=stage)
        print(f"\n== {stage} ({len(arms)} arms)")
        for arm in arms:
            if stage == "s2" and not a.all:
                continue
            print(f"  {arm.name:28s} seeds {len(arm.seeds):2d}  {arm.description}")
        if stage == "s2" and not a.all:
            print(f"  ({len(arms)} tuning arms; --all to list)")
    print("\n== batches:", ", ".join(batches.BATCHES))


def cmd_status(a):
    for name, fn in batches.BATCHES.items():
        ts = fn()
        done = sum(tasks.is_done(t) for t in ts)
        print(f"{name:14s} {done:4d}/{len(ts):4d} done")


def cmd_parts(a):
    batches.write_parts(a.batch, per_part=a.per_part)


def cmd_graphs(a):
    from experiments import graph_sources as graphs
    graphs.main(a.what)


def cmd_gate(a):
    ok = tasks.gate_g1(smoke=a.smoke)
    return 0 if ok else 1


def cmd_version(a):
    from experiments import version
    print(json.dumps(version.record(), indent=2))


def cmd_smoke(a):
    """Every verb once with a tiny budget in results/smoke (end-to-end check of the pipeline)."""
    t0 = time.time()
    chain = [
        ({"verb": "calibrate"}, None), ({"verb": "identify"}, None),
        ({"verb": "front", "args": {"k": 4}}, None), ({"verb": "front", "args": {"k": 1}}, None),
        ({"verb": "baseline", "args": {"arm": "rules_default"}}, None),
        ({"verb": "tune_rules"}, None),
        ({"verb": "baseline", "args": {"arm": "pid_simc"}}, None),
        ({"verb": "train", "args": {"arm": "mlp_residual", "seed": 0}}, None),
        ({"verb": "train", "args": {"arm": "gat_mechanism", "seed": 0}}, None),
        ({"verb": "train", "args": {"arm": "gat_rewired_mechanism", "seed": 1}}, None),
        ({"verb": "train", "args": {"arm": "mmlp_mechanism", "seed": 0}}, None),
        ({"verb": "train", "args": {"arm": "ppo_mlp", "seed": 0}}, None),
        ({"verb": "train", "args": {"arm": "mlp_residual_rarl", "seed": 0}}, None),
        ({"verb": "stress", "args": {"arm": "mlp_residual", "seed": 0, "family": "sensors"}}, None),
        ({"verb": "morris", "args": {"shard": 1, "shards": 50}}, None),
        ({"verb": "g0"}, None),
    ]
    failures = []
    for task, _ in chain:
        try:
            tasks.run(task, smoke=True, force=True, jobs=1)
        except Exception as e:
            import traceback
            traceback.print_exc()
            failures.append((tasks.task_id(task), repr(e)))
    print(f"\nSmoke: {len(chain) - len(failures)}/{len(chain)} tasks passed in {time.time() - t0:.0f}s")
    for f in failures:
        print("  FAILED", f)
    return 1 if failures else 0


def main(argv=None):
    p = argparse.ArgumentParser(prog="python -m experiments", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("task")
    s.add_argument("verb", choices=list(tasks.VERBS))
    s.add_argument("args", nargs="*", help="key=value")
    s.add_argument("--smoke", action="store_true")
    s.add_argument("--force", action="store_true")
    s.add_argument("--jobs", type=int, default=int(os.environ.get("HYDRO_JOBS", "4")))
    s.set_defaults(fn=cmd_task)

    s = sub.add_parser("run")
    s.add_argument("arms", nargs="+")
    s.add_argument("--seeds", nargs="+", type=int)
    s.add_argument("--timesteps", type=int)
    s.add_argument("--smoke", action="store_true")
    s.add_argument("--force", action="store_true")
    s.add_argument("--jobs", type=int, default=4)
    s.set_defaults(fn=cmd_run)

    s = sub.add_parser("freeze")
    s.add_argument("what", choices=["scale", "pid_simc", "rules_tuned"])
    s.add_argument("--smoke", action="store_true")
    s.set_defaults(fn=cmd_freeze)

    for name, fn in (("select-w", cmd_select_w), ("select-hyper", cmd_select_hyper)):
        s = sub.add_parser(name)
        s.add_argument("--smoke", action="store_true")
        s.set_defaults(fn=fn)

    s = sub.add_parser("graphs")
    s.add_argument("what", choices=["mechanism", "causal_sim", "causal_data", "recovery", "compare"])
    s.set_defaults(fn=cmd_graphs)

    s = sub.add_parser("gate")
    s.add_argument("which", choices=["g1"])
    s.add_argument("--smoke", action="store_true")
    s.set_defaults(fn=cmd_gate)

    s = sub.add_parser("list")
    s.add_argument("--all", action="store_true")
    s.set_defaults(fn=cmd_list)
    sub.add_parser("status").set_defaults(fn=cmd_status)
    sub.add_parser("version").set_defaults(fn=cmd_version)
    sub.add_parser("smoke").set_defaults(fn=cmd_smoke)

    s = sub.add_parser("parts")
    s.add_argument("batch")
    s.add_argument("--per-part", type=int, default=None, help="tasks per part (default: per batch)")
    s.set_defaults(fn=cmd_parts)

    args = p.parse_args(argv)
    return args.fn(args) or 0


if __name__ == "__main__":
    sys.exit(main())
