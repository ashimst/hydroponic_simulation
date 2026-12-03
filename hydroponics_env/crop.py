"""Lettuce crop: growth (Van Henten 1994), root-zone response, health and greenness.

Dry weights are per m2 of crop area (kg/m2). All rates are per second.
Transpiration is in ``climate.transpiration`` (Penman-Monteith).
"""
from __future__ import annotations

import math


def leaf_area_index(c, X_sdw: float) -> float:
    return c.c_lar * (1.0 - c.c_tau) * max(X_sdw, 0.0)


def canopy_cover(c, X_sdw: float) -> float:
    return 1.0 - math.exp(-c.c_K * leaf_area_index(c, X_sdw))


def shoot_dry_kg_m2(c, X_nsdw: float, X_sdw: float) -> float:
    """Shoot (marketable head) dry weight: the root share of the plant is not sold."""
    return (max(X_nsdw, 0.0) + max(X_sdw, 0.0)) * (1.0 - c.c_tau)


def growth(c, X_nsdw, X_sdw, par, co2_kg_m3, T, multiplier):
    """Van Henten (1994) lettuce growth with canopy light saturation.

    Returns (dX_nsdw, dX_sdw, net CO2 uptake) in kg/m2/s. ``multiplier`` in
    [0, 1] scales photosynthesis (root zone x health).
    """
    X_nsdw = max(X_nsdw, 0.0)
    X_sdw = max(X_sdw, 1e-9)
    r_gr = (c.c_gr_max * X_nsdw / (c.c_gamma * X_sdw + X_nsdw)
            * c.c_Q10_gr ** ((T - 20.0) / 10.0))
    gamma = c.c_Gamma * c.c_Q10_Gamma ** ((T - 20.0) / 10.0)
    g_car = max(c.c_car1 * T * T + c.c_car2 * T + c.c_car3, 1e-6)
    g_co2 = 1.0 / (1.0 / c.g_bnd + 1.0 / c.g_stm + 1.0 / g_car)
    co2_drive = g_co2 * max(co2_kg_m3 - gamma, 0.0)
    # Van Henten's response is unbounded in PAR; lettuce canopies saturate (Both 1997)
    par_eff = c.par_sat_W_m2 * (1.0 - math.exp(-par / c.par_sat_W_m2))
    light_drive = c.c_eps * par_eff
    f_phot_max = (light_drive * co2_drive / (light_drive + co2_drive)
                  if light_drive + co2_drive > 0 else 0.0)
    f_phot = canopy_cover(c, X_sdw) * f_phot_max * multiplier
    f_resp = ((c.c_resp_sht * (1.0 - c.c_tau) + c.c_resp_rt * c.c_tau) * X_sdw
              * c.c_Q10_resp ** ((T - 25.0) / 10.0))
    growth_resp = (1.0 - c.c_beta) / c.c_beta * r_gr * X_sdw
    dX_sdw = r_gr * X_sdw
    dX_nsdw = c.c_alpha * f_phot - dX_sdw - f_resp - growth_resp
    co2_uptake = f_phot - (f_resp + growth_resp) / c.c_alpha
    return dX_nsdw, dX_sdw, co2_uptake


def _band(x, lo_zero, lo_one, hi_one, hi_zero, floor=0.0):
    """1 inside [lo_one, hi_one], linear down to ``floor`` at lo_zero / hi_zero."""
    if x < lo_one:
        v = (x - lo_zero) / (lo_one - lo_zero)
    elif x > hi_one:
        v = (hi_zero - x) / (hi_zero - hi_one)
    else:
        return 1.0
    return max(floor, min(1.0, v))


def _ramp(x):
    return min(max(x, 0.0), 1.0)


def iron_availability(c, pH: float) -> float:
    """Fe availability factor: chelated iron precipitates as the solution turns alkaline."""
    return 1.0 - (1.0 - c.fe_min) * _ramp((pH - c.fe_onset_ph) / c.fe_span_ph)


def root_zone_factors(c, res, pH, EC, T_water, V):
    """Per-factor root-zone suitability in [0, 1] (growth rate multipliers)."""
    return {
        "ph": _band(pH, c.ph_zero_lo, c.ph_opt_lo, c.ph_opt_hi, c.ph_zero_hi),
        "ec": _band(EC, -0.18, 1.0, 2.2, 4.5),                 # deficiency below 1.0; osmotic above 2.2
        "water_temp": _band(T_water, 4.6, 16.0, 24.0, 32.6),  # 0.3 at 8 C and 30 C
        "volume": _band(V, res.pump_intake_L, res.pump_intake_L + 5.0, 1e9, 2e9),
    }


def stress_level(pH, EC, T_water, volume_factor, T, vpd, rh):
    """Damaging stress in [0, 1] and its components (sub-optimal conditions only slow growth)."""
    parts = {
        # chronic: harmless within 4-8 (reduced growth and Fe chlorosis carry the cost there);
        # root damage only at extreme pH (9 gives 0.4)
        "ph": _ramp((abs(pH - 6.0) - 2.0) / 2.5),
        "ec_high": _ramp((EC - 2.8) / 1.5),               # osmotic / salt burn
        "ec_low": _ramp((0.4 - EC) / 0.4),                # starvation
        "water_hot": _ramp((T_water - 25.0) / 5.0),       # low oxygen, root rot
        "water_cold": _ramp((8.0 - T_water) / 6.0),
        "dry_roots": 1.0 - volume_factor,
        "heat": _ramp((T - 30.0) / 8.0),
        "cold": _ramp((4.0 - T) / 6.0),
        "vpd": _ramp((vpd - 2.5) / 2.0),                  # severe wilting only
        "humidity": 0.35 * _ramp((rh - 90.0) / 10.0),     # disease pressure
    }
    return max(parts.values()), parts


def health_rate(c, H, stress):
    """dH/dt (1/s): damage above a 0.2 stress threshold, slow recovery below it."""
    if stress > 0.2:
        rate = -c.health_damage_per_h * (stress - 0.2) / 0.8
    else:
        rate = c.health_recovery_per_h * (1.0 - H)
    return rate / 3600.0


def greenness_target(c, H, EC, pH):
    """Leaf colour the plant moves toward: health, nitrogen supply (EC) and iron availability."""
    return 0.35 + 0.55 * H * _ramp(EC / 1.0) * iron_availability(c, pH)


def greenness_rate(c, G, H, EC, pH):
    return (greenness_target(c, H, EC, pH) - G) / (c.greenness_tau_h * 3600.0)
