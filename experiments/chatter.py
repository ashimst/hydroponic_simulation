"""Actuator chatter for finished runs: on/off transitions per day on the 24 held-out scenarios.

    python -m experiments.chatter [--stage benchmark] [--arms ...]

Runs predate the switching metric in ``evaluate.run_episode``; this replays each saved
model (or baseline) on the same deterministic scenarios and writes chatter.json next to
eval.json. Relay switches (fans, heater, lamp, cooler) are what wears real hardware;
dosing pumps pulse by design and are reported separately.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from . import registry
from .agents import PolicyActor, load_model
from .evaluate import evaluate_point
from .runner import RESULTS, load_selected


def chatter(arm_name: str, seed: int, stage_root: Path, weights) -> dict:
    arm = registry.get(arm_name)
    folder = stage_root / arm_name / f"seed_{seed}"
    out = folder / "chatter.json"
    if out.exists():
        return json.loads(out.read_text(encoding="utf-8"))
    actor = PolicyActor(arm, load_model(arm, folder / "model.zip")) if arm.learns else None
    setpoints = None
    if arm.controller == "rules_tuned":
        from controllers import RuleSetpoints
        setpoints = RuleSetpoints(**json.loads((folder / "eval.json").read_text(encoding="utf-8"))["setpoints"])
    p = evaluate_point(arm, weights, actor=actor, setpoints=setpoints)
    keys = [k for k in p["mean"] if "switches_per_day" in k]
    rec = {"arm": arm_name, "seed": seed, **{k: p["mean"][k] for k in keys},
           "check_score": p["score"]}
    out.write_text(json.dumps(rec, indent=2), encoding="utf-8")
    print(f"{arm_name:18s} seed {seed}: relay switches/day {rec['relay_switches_per_day']:.1f}")
    return rec


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="benchmark")
    ap.add_argument("--arms", nargs="*")
    ap.add_argument("--shard", default="1/1")
    a = ap.parse_args(argv)
    i, n = map(int, a.shard.split("/"))
    weights = np.array(load_selected(RESULTS)["weights"])
    root = RESULTS / a.stage
    tasks = sorted((p.parent.parent.name, int(p.parent.name.split("_")[1]))
                   for p in root.glob("*/seed_*/eval.json") if not a.arms or p.parent.parent.name in a.arms)
    for name, seed in tasks[i - 1::n]:
        chatter(name, seed, root, weights)


if __name__ == "__main__":
    main()
