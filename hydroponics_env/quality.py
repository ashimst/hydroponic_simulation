"""Crop quality at harvest: what a buyer grades.

Q in [0, 1] = visual x (1 - tipburn) x (1 - bolting)

visual   health x greenness (both seen by the camera) x (1 - necrosis).
         Greenness falls with poor nitrogen (low EC) and with iron deficiency
         at high pH (chlorosis, crop.py). Necrosis is permanent leaf damage that
         builds while stress is severe, so visual quality does not fully recover.

tipburn  calcium-deficiency burn of young leaves. Calcium moves only with the
         water stream, so the hazard is

             rate x growth activity x (1 - Ca supply)

         Growth activity is the relative growth rate (fast-growing young leaves
         demand Ca). Ca supply is the larger of
           - transpiration supply: leaf transpiration relative to the rate that
             meets demand (more airflow and moderate VPD raise it; still,
             humid days lower it), and
           - root-pressure supply: humid nights push xylem sap into the inner
             leaves (Collier & Tibbitts 1984), so higher night humidity HELPS;
         both reduced by salinity (high EC suppresses Ca uptake; Lee et al. 2013).
         Light acts only through the growth rate: there is no absolute
         daylight threshold the rig cannot influence.

bolting  thermal time above a base temperature; no visible bolting before an
         onset dose, then a linear rise to a fully bolted head.

Tipburn, bolting and necrosis are irreversible accumulators. ``grade(Q)`` maps
quality to the marketable share of the head.
"""
from __future__ import annotations

import math

UMOL_PER_J_PAR = 4.57


def _ramp(x: float) -> float:
    return min(max(x, 0.0), 1.0)


class QualityTracker:
    def __init__(self, qcfg):
        self.cfg = qcfg
        self.reset()

    def reset(self, health: float = 1.0, greenness: float = 0.7):
        self.tipburn = 0.0
        self.degree_hours = 0.0
        self.necrosis = 0.0
        self.visual = self._visual(health, greenness)

    def _visual(self, health: float, greenness: float) -> float:
        return _ramp(health) * _ramp((greenness - 0.35) / 0.5) * (1.0 - self.necrosis)

    @property
    def bolting(self) -> float:
        q = self.cfg
        return _ramp((self.degree_hours - q.bolting_onset_degree_h) / q.bolting_span_degree_h)

    @property
    def value(self) -> float:
        return self.visual * (1.0 - self.tipburn) * (1.0 - self.bolting)

    def ca_supply(self, E_leaf: float, rh: float, ec: float) -> dict:
        q = self.cfg
        transp = _ramp(E_leaf / q.ca_transp_ref_kg_m2s)
        root_pressure = _ramp((rh - q.ca_night_rh_lo) / (q.ca_night_rh_hi - q.ca_night_rh_lo))
        salinity = 1.0 - q.ca_salinity_max_loss * _ramp((ec - q.ca_salinity_ec) / q.ca_salinity_span)
        return {"transpiration": transp, "root_pressure": root_pressure, "salinity": salinity,
                "supply": max(transp, root_pressure) * salinity}

    def update(self, dt_h: float, E_leaf: float, rh: float, ec: float, T_air: float, stress: float,
               growth_g: float, fresh_weight_g: float, health: float, greenness: float) -> dict:
        q = self.cfg
        rgr_day = growth_g / max(fresh_weight_g, 1e-6) * 24.0 / dt_h
        activity = min(max(rgr_day, 0.0) / q.tipburn_rgr_ref_per_day, 1.5)
        ca = self.ca_supply(E_leaf, rh, ec)
        hazard = q.tipburn_rate_per_h * activity * (1.0 - ca["supply"])
        self.tipburn += (1.0 - self.tipburn) * (1.0 - math.exp(-hazard * dt_h))
        self.degree_hours += max(T_air - q.bolting_base_C, 0.0) * dt_h
        if stress > q.necrosis_stress:
            rate = q.necrosis_rate_per_h * (stress - q.necrosis_stress) / (1.0 - q.necrosis_stress)
            self.necrosis += (1.0 - self.necrosis) * (1.0 - math.exp(-rate * dt_h))
        self.visual = self._visual(health, greenness)
        return {"quality": self.value, "q_visual": self.visual, "q_tipburn": self.tipburn,
                "q_bolting": self.bolting, "q_necrosis": self.necrosis, "tipburn_hazard": hazard,
                **{f"ca_{k}": v for k, v in ca.items()}}

    def state(self) -> dict:
        return {"tipburn": self.tipburn, "degree_hours": self.degree_hours, "necrosis": self.necrosis,
                "visual": self.visual}

    def load(self, s: dict):
        self.tipburn, self.degree_hours = s["tipburn"], s["degree_hours"]
        self.necrosis, self.visual = s["necrosis"], s["visual"]


def grade(qcfg, Q: float) -> float:
    """Marketable share of a head: 0 below ``reject_below``, 1 at ``premium_from`` and above."""
    return _ramp((Q - qcfg.grade_reject_below) / (qcfg.grade_premium_from - qcfg.grade_reject_below))
