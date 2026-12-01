"""Figures for the Pareto front (reward stage) and the benchmark."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from . import pareto  # noqa: E402

AXES = [("yield_g", "marketable yield (g/plant)"), ("quality", "quality Q"),
        ("energy_kwh", "energy (kWh/plant/cycle)"), ("resource_units", "resources (units/plant/cycle)")]
PAIRS = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]


def plot_front(points, grid_points, chosen: int, out_dir: Path):
    """Pairwise projections (yield vs quality first) + parallel coordinates."""
    out_dir = Path(out_dir)
    rl = [p for p in points if p["feasible"]]
    mask = pareto.non_dominated(np.array([pareto.to_space(p["objectives"]) for p in rl])) if rl else []
    grid_ok = [p for p in grid_points if p["feasible"]]

    fig, axes = plt.subplots(2, 3, figsize=(15, 9))
    for ax, (i, j) in zip(axes.flat, PAIRS):
        xi, yi = AXES[i][0], AXES[j][0]
        ax.scatter([p["objectives"][xi] for p in grid_ok], [p["objectives"][yi] for p in grid_ok],
                   s=18, c="#9aa0a6", label="tuned rules grid")
        if grid_points:
            d = grid_points[0]["objectives"]
            ax.scatter([d[xi]], [d[yi]], marker="s", s=60, c="black", label="default rules")
        for p, nd in zip(rl, mask):
            ax.scatter(p["objectives"][xi], p["objectives"][yi], s=40, c="#1a73e8" if nd else "#a8c7fa",
                       edgecolors="none")
        c = points[chosen]["objectives"]
        ax.scatter([c[xi]], [c[yi]], marker="*", s=260, c="#d93025", label="selected w*")
        ax.set_xlabel(AXES[i][1])
        ax.set_ylabel(AXES[j][1])
        ax.grid(alpha=0.3)
    axes.flat[0].legend(fontsize=8)
    fig.suptitle("Reward stage: RL front (blue = non-dominated) vs tuned rules")
    fig.tight_layout()
    fig.savefig(out_dir / "front_pairs.png", dpi=130)
    plt.close(fig)

    if rl:
        M = np.array([[p["objectives"][k] for k, _ in AXES] for p in rl])
        lo, hi = M.min(0), M.max(0)
        span = np.where(hi > lo, hi - lo, 1.0)
        fig, ax = plt.subplots(figsize=(9, 5))
        for row, nd in zip((M - lo) / span, mask):
            ax.plot(range(4), row, c="#1a73e8" if nd else "#d2e3fc", alpha=0.9 if nd else 0.6)
        c = (np.array([points[chosen]["objectives"][k] for k, _ in AXES]) - lo) / span
        ax.plot(range(4), c, c="#d93025", lw=3, label="selected w*")
        ax.set_xticks(range(4), [label for _, label in AXES], fontsize=8)
        ax.set_ylabel("min-max scaled (costs: higher = more spent)")
        ax.legend()
        fig.tight_layout()
        fig.savefig(out_dir / "front_parallel.png", dpi=130)
        plt.close(fig)


def plot_benchmark(rows, out_dir: Path):
    """Yield vs quality per arm (mean over seeds), marker size ~ energy + resources (relative to rules)."""
    from hydroponics_env.objectives import SCALE
    fig, ax = plt.subplots(figsize=(9, 6))
    for r in rows:
        use = r["energy_kwh"] / SCALE[2] + r["resource_units"] / SCALE[3]
        ax.scatter(r["yield_g"], r["quality"], s=30 + 60.0 * use, alpha=0.7,
                   c="#1a73e8" if r["feasible_rate"] == 1.0 else "#d93025")
        ax.annotate(r["arm"], (r["yield_g"], r["quality"]), fontsize=7, xytext=(3, 3), textcoords="offset points")
    ax.set_xlabel("marketable yield (g/plant)")
    ax.set_ylabel("quality Q")
    ax.set_title("Benchmark under w* (size ~ energy + resources used; red = lost a crop)")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(Path(out_dir) / "benchmark.png", dpi=130)
    plt.close(fig)
