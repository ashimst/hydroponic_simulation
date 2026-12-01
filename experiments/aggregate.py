"""Benchmark table: every stage-2 arm under the fixed reward w*.

Columns: the four objectives (mean over seeds, std), the w* score, how many
seeds kept every crop alive, and whether the arm Pareto-dominates the tuned
rules on all four objectives.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

from . import pareto, registry
from .runner import task_dir

COLS = ["yield_g", "quality", "energy_kwh", "resource_units"]


def _rows(root: Path):
    rows = []
    for arm in registry.select(stage="benchmark"):
        runs = [json.loads(p.read_text(encoding="utf-8"))
                for p in sorted((Path(root) / arm.stage / arm.name).glob("seed_*/eval.json"))]
        if not runs:
            continue
        pts = [r["points"][0] for r in runs]
        row = {"arm": arm.name, "group": arm.group, "seeds": len(pts),
               "feasible_rate": float(np.mean([p["feasible"] for p in pts])),
               "score": float(np.mean([p["score"] for p in pts])),
               "score_std": float(np.std([p["score"] for p in pts]))}
        for c in COLS:
            v = [p["objectives"][c] for p in pts]
            row[c], row[c + "_std"] = float(np.mean(v)), float(np.std(v))
        rows.append(row)
    return rows


def aggregate(root: Path) -> str:
    root = Path(root)
    rows = _rows(root)
    if not rows:
        return f"no benchmark results under {root / 'benchmark'}"
    tuned = next((r for r in rows if r["arm"] == "rules_tuned"), None)
    for r in rows:
        r["dominates_tuned_rules"] = bool(tuned and r is not tuned and pareto.dominates(
            pareto.to_space({c: r[c] for c in COLS}), pareto.to_space({c: tuned[c] for c in COLS})))
    rows.sort(key=lambda r: (r["group"], -r["score"]))

    out = root / "benchmark"
    with open(out / "benchmark.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    lines = ["| group | arm | seeds | yield g/plant | quality | energy kWh/plant | resources units/plant | w* score | "
             "feasible | dominates tuned rules |", "|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['group']} | {r['arm']} | {r['seeds']} | {r['yield_g']:.0f} ± {r['yield_g_std']:.0f} | "
                     f"{r['quality']:.2f} ± {r['quality_std']:.2f} | {r['energy_kwh']:.2f} | "
                     f"{r['resource_units']:.1f} | {r['score']:.3f} ± {r['score_std']:.3f} | "
                     f"{r['feasible_rate']:.2f} | {'yes' if r['dominates_tuned_rules'] else ''} |")
    sel = root / "reward" / "selected.json"
    if sel.exists():
        s = json.loads(sel.read_text(encoding="utf-8"))
        lines = [f"Reward w* = {[round(x, 3) for x in s['weights']]} ({s['reason']})", ""] + lines
    table = "\n".join(lines)
    (out / "benchmark.md").write_text(table + "\n", encoding="utf-8")
    try:
        from .plots import plot_benchmark
        plot_benchmark(rows, out)
    except Exception as e:
        print(f"(benchmark plot skipped: {e!r})")
    return table
