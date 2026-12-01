"""Split a stage into (arm, seed) tasks and assign them to people or machines.

The manifest is a CSV with one row per task: estimated hours and an assignee.
Assignment is greedy longest-job-first. Tasks are idempotent, so re-running a
worker resumes where it stopped.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

from . import registry
from .runner import RESULTS, SMOKE_RESULTS, task_dir

# Training env-steps/s by kind until `speedtest` measured this machine (results/smoke/fps.json)
DEFAULT_FPS = {"ppo/mlp": 900, "ppo/graph": 450, "rppo/mlp": 80, "sac/mlp": 450}
EVAL_EPISODE_S = 2.0          # one 35-day evaluation episode incl. policy inference
N_SCENARIOS = 24


def kind(arm) -> str:
    return f"{arm.agent}/{'graph' if arm.policy.startswith('graph') else 'mlp'}"


def load_fps() -> dict:
    path = SMOKE_RESULTS / "fps.json"
    return {**DEFAULT_FPS, **(json.loads(path.read_text()) if path.exists() else {})}


def estimate_hours(arm, timesteps=None, fps=None) -> float:
    from .rules_grid import grid
    if arm.controller == "rules_grid":
        return len(grid()) * 12 * EVAL_EPISODE_S / 3600.0
    eval_h = N_SCENARIOS * EVAL_EPISODE_S / 3600.0
    if not arm.learns:
        return eval_h
    fps = fps or load_fps()
    return (timesteps or arm.timesteps) / fps.get(kind(arm), 300) / 3600.0 + eval_h


def build_tasks(arms, seeds=None, timesteps=None):
    fps = load_fps()
    tasks = []
    for arm in arms:
        for seed in (seeds if (seeds and arm.learns and len(arm.seeds) > 1) else arm.seeds):
            tasks.append({"task_id": f"{arm.name}__s{seed}", "arm": arm.name, "stage": arm.stage,
                          "group": arm.group, "seed": seed,
                          "est_hours": round(estimate_hours(arm, timesteps, fps), 2)})
    return tasks


def assign(tasks, workers, by_group=False):
    load = {w: 0.0 for w in workers}
    if by_group:
        groups = {}
        for t in tasks:
            groups.setdefault(t["group"], []).append(t)
        for _, group in sorted(groups.items(), key=lambda kv: -sum(t["est_hours"] for t in kv[1])):
            w = min(load, key=load.get)
            for t in group:
                t["assignee"] = w
            load[w] += sum(t["est_hours"] for t in group)
    else:
        for t in sorted(tasks, key=lambda t: -t["est_hours"]):
            w = min(load, key=load.get)
            t["assignee"] = w
            load[w] += t["est_hours"]
    return tasks, load


COLS = ["task_id", "arm", "stage", "group", "seed", "est_hours", "assignee"]


def write_manifest(tasks, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLS)
        w.writeheader()
        for t in sorted(tasks, key=lambda t: (t["assignee"], t["group"], t["arm"], t["seed"])):
            w.writerow({k: t[k] for k in COLS})


def read_manifest(path: Path):
    with open(path) as f:
        return [{**r, "seed": int(r["seed"]), "est_hours": float(r["est_hours"])} for r in csv.DictReader(f)]


def status(tasks, root: Path = RESULTS):
    for t in tasks:
        t["done"] = (task_dir(root, registry.get(t["arm"]), t["seed"]) / "eval.json").exists()
    return tasks


def shard(tasks, index: int, count: int):
    """Task i goes to shard i % count (1-based ``index``)."""
    ordered = sorted(tasks, key=lambda t: t["task_id"])
    return [t for i, t in enumerate(ordered) if i % count == index - 1]
