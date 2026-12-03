"""The four objectives of a crop cycle and how they become a reward. No currency.

Every step the env reports ``info["objectives"]``: per-step increments, all in
the "higher is better" sense, whose sum over an episode is the per-cycle result
(all per plant, so the numbers don't depend on how big the greenhouse is):

  index  name            per step                          episode sum
  0      yield_g         change in marketable g/plant      marketable harvest, g/plant
  1      quality         change in quality Q               Q_final - Q_0
  2      energy_kwh      -kWh/plant used this step         -electrical energy, kWh/plant
  3      resource_units  -resource units/plant this step   -consumables, resource units/plant

A resource unit is the cost of 1 ml of nutrient concentrate; water and pH
chemicals are converted with global-average relative unit costs
(``config.ResourceConfig``), so only price *ratios* enter, never a currency.

On crop loss the final step returns the yield and quality accumulated so far
(``yield -> 0``, ``Q -> 0``), so a lost crop is worth exactly nothing; it is
also a hard constraint in evaluation (any loss makes a policy infeasible).

Crop loss is enforced in training too: the step on which the crop dies also
pays ``CROP_LOSS_PENALTY`` (in normalised reward units, whatever w is). Without
it, a cost-heavy w makes letting the crop die nearly free, since an early death
also stops all further energy and resource use. The objectives themselves stay
physical; the penalty only enters the reward.

The scalar reward is ``w . (increments / SCALE)`` for a preference ``w`` on the
simplex. ``SCALE`` is the default rule controller's mean per-cycle result on the
training years (nominal physics), so every objective is measured relative to
that baseline (1.0 = "one rule-controller cycle's worth"; quality: one
market-grade band). ``SCALE`` and the selected preference w* are frozen in
``frozen/scale.json`` and ``frozen/wstar.json`` (written by the calibrate and
select-w steps, committed at the freeze tag); the values below are the
fall-backs used before calibration (smoke tests, G0).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

NAMES = ("yield_g", "quality", "energy_kwh", "resource_units")
N_OBJ = len(NAMES)
UNITS = {"yield_g": "g/plant", "quality": "0-1", "energy_kwh": "kWh/plant", "resource_units": "units/plant"}

FROZEN = Path(__file__).resolve().parents[1] / "frozen"
QUALITY_SCALE = 0.3          # one market-grade band


def _frozen(name: str):
    path = FROZEN / name
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


_scale = _frozen("scale.json")
SCALE = np.array(_scale["scale"] if _scale else [300.0, QUALITY_SCALE, 15.0, 15.0])
SCALE_IS_FROZEN = _scale is not None

# Paid once when the crop dies: more than any saving a policy could make by ending a
# cycle early (one cycle of energy + resources is ~1 per unit weight after SCALE).
CROP_LOSS_PENALTY = 3.0

# Default preference: the selected w* once frozen, else a quality-first placeholder.
_w = _frozen("wstar.json")
DEFAULT_WEIGHTS = np.array(_w["weights"] if _w else [0.25, 0.35, 0.2, 0.2])
WSTAR_IS_FROZEN = _w is not None


def normalise(increments: np.ndarray) -> np.ndarray:
    return np.asarray(increments, dtype=np.float64) / SCALE


def scalarise(increments: np.ndarray, weights) -> float:
    return float(np.dot(np.asarray(weights, dtype=np.float64), normalise(increments)))


def validate_weights(weights) -> np.ndarray:
    w = np.asarray(weights, dtype=np.float64).reshape(N_OBJ)
    if (w < 0).any() or w.sum() <= 0:
        raise ValueError(f"weights must be non-negative and not all zero, got {w}")
    return w / w.sum()


def cycle_result(totals: dict) -> dict:
    """Per-cycle objectives in physical units (minimisation targets kept as amounts used)."""
    return {"yield_g": totals["marketable_g"], "quality": totals["quality"],
            "energy_kwh": totals["energy_kwh"], "resource_units": totals["resource_units"]}


def as_maximisation(result: dict) -> np.ndarray:
    """[yield, quality, -energy, -resources]: every axis 'higher is better'."""
    return np.array([result["yield_g"], result["quality"],
                     -result["energy_kwh"], -result["resource_units"]])
