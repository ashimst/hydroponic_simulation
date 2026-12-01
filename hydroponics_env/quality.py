"""Crop quality at harvest: what a buyer grades, built from what the rig can see.

Quality Q in [0, 1] = visual x (1 - tipburn) x (1 - bolting):

  visual    camera health index x greenness (both measured by the top-down camera)
  tipburn   calcium-deficiency leaf-edge burn. Risk rises with fast growth under
            (a) a daily light integral well above what sunlight alone gives
                (e.g. lamps left on through the night),
            (b) humid, dark periods (low transpiration carries little calcium),
            (c) high EC (salinity suppresses calcium uptake),
            (d) dry air (high VPD scorches leaf margins).
  bolting   heat-induced bolting / bitterness, from degree-hours above a base
            air temperature.

Tipburn and bolting are irreversible accumulators; visual follows health and
greenness and can recover. ``grade(Q)`` maps quality to the marketable share of
the head, so a large but burnt or bolted head is worth little.
"""
from __future__ import annotations

import math

UMOL_PER_J_PAR = 4.57           # photon flux per W of PAR (sunlight / white LED, approx.)


def _ramp(x: float) -> float:
    return min(max(x, 0.0), 1.0)


class QualityTracker:
    def __init__(self, qcfg):
        self.cfg = qcfg
        self.reset()

    def reset(self, health: float = 1.0, greenness: float = 0.7):
        self.dli_mol = 0.0          # 24 h moving daily light integral, mol/m2/day
        self.tipburn = 0.0
        self.degree_hours = 0.0
        self.visual = self._visual(health, greenness)

    @staticmethod
    def _visual(health: float, greenness: float) -> float:
        return _ramp(health) * _ramp((greenness - 0.35) / 0.5)

    @property
    def bolting(self) -> float:
        return 1.0 - math.exp(-self.degree_hours / self.cfg.bolting_degree_hours_scale)

    @property
    def value(self) -> float:
        return self.visual * (1.0 - self.tipburn) * (1.0 - self.bolting)

    def risks(self, par: float, rh: float, ec: float, vpd: float = 0.0) -> dict:
        q = self.cfg
        return {
            "light": _ramp((self.dli_mol - q.tipburn_dli_mol) / q.tipburn_dli_span_mol),
            "humid_dark": _ramp((rh - q.tipburn_rh) / 10.0) if par < 5.0 else 0.0,
            "salinity": _ramp((ec - q.tipburn_ec) / q.tipburn_ec_span),
            "dry_air": _ramp((vpd - q.tipburn_vpd_kPa) / q.tipburn_vpd_span_kPa),
        }

    def update(self, dt_h: float, par: float, rh: float, ec: float, vpd: float, T_air: float,
               growth_g: float, fresh_weight_g: float, health: float, greenness: float) -> dict:
        q = self.cfg
        # Daily light integral as a 24 h exponential moving average of the instantaneous rate
        dli_now = par * UMOL_PER_J_PAR * 86400.0 / 1e6
        self.dli_mol += (dli_now - self.dli_mol) * min(dt_h / 24.0, 1.0)

        # Tipburn only develops in actively expanding leaves: scale by relative growth rate
        rgr_day = growth_g / max(fresh_weight_g, 1e-6) * 24.0 / dt_h
        activity = min(max(rgr_day, 0.0) / q.tipburn_rgr_ref_per_day, 1.5)
        risk = self.risks(par, rh, ec, vpd)
        hazard = q.tipburn_rate_per_h * activity * max(risk.values())
        self.tipburn += (1.0 - self.tipburn) * (1.0 - math.exp(-hazard * dt_h))

        self.degree_hours += max(T_air - q.bolting_base_C, 0.0) * dt_h
        self.visual = self._visual(health, greenness)
        return {"quality": self.value, "q_visual": self.visual, "q_tipburn": self.tipburn,
                "q_bolting": self.bolting, "dli_mol": self.dli_mol,
                **{f"tipburn_risk_{k}": v for k, v in risk.items()}}


def grade(qcfg, Q: float) -> float:
    """Marketable share of a head: 0 below ``reject_below``, 1 at ``premium_from`` and above."""
    return _ramp((Q - qcfg.grade_reject_below) / (qcfg.grade_premium_from - qcfg.grade_reject_below))
