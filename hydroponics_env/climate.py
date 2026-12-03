"""Greenhouse air physics: psychrometrics, air exchange, evaporative cooling, sky and canopy.

Pure functions in SI units (temperatures in C). Anything that depends on air
pressure takes a ``site.SitePhysics``.
"""
from __future__ import annotations

import math

from .site import (CP_AIR, LATENT_HEAT, sat_slope_kPa_K, sat_vapour_pressure_kPa,  # noqa: F401  (re-exported)
                   vapour_density_from_pressure, vapour_pressure_from_density)

STEFAN = 5.670e-8
KMH_TO_MS = 1.0 / 3.6
UMOL_PER_J_PAR = 4.57


def sat_vapour_density(T: float) -> float:
    """Saturated water-vapour density, kg/m3."""
    return vapour_density_from_pressure(sat_vapour_pressure_kPa(T), T)


def vapour_density(T: float, rh_pct: float) -> float:
    return sat_vapour_density(T) * rh_pct / 100.0


def relative_humidity(T: float, chi: float) -> float:
    return 100.0 * chi / sat_vapour_density(T)


def vpd_kPa(T: float, chi: float) -> float:
    return max(sat_vapour_pressure_kPa(T) - vapour_pressure_from_density(chi, T), 0.0)


# ---------------------------------------------------------------- air exchange
def fan_flow_m3_s(act, inlet_on: float, exhaust_on: float) -> float:
    """Mechanical ventilation: a balanced pair, or one pressure-limited fan."""
    n_on = inlet_on + exhaust_on
    if n_on >= 2:
        return act.fan_flow_m3h / 3600.0
    if n_on >= 1:
        return act.fan_flow_m3h * act.single_fan_efficiency / 3600.0
    return 0.0


def infiltration_m3_s(gh, wind_m_s: float) -> float:
    return (gh.infiltration_ach + gh.infiltration_wind_ach_per_ms * wind_m_s) * gh.volume_m3 / 3600.0


def canopy_air_speed(act, inlet_on: float, exhaust_on: float, cooler_on: float) -> float:
    return (act.air_speed_base_m_s + act.air_speed_per_fan_m_s * (inlet_on + exhaust_on)
            + act.air_speed_cooler_m_s * cooler_on)


def cooler_supply(act, sp, cooler_on: float, T_out: float, rh_out: float):
    """Evaporative pad: (supply flow m3/s, supply T C, supply vapour density kg/m3).

    The pad cools outdoor air toward its wet bulb (at the site pressure); the
    sensible heat removed evaporates water into the supply air (adiabatic).
    """
    chi_out = vapour_density(T_out, rh_out)
    if cooler_on <= 0.0:
        return 0.0, T_out, chi_out
    T_sup = T_out - act.cooler_effectiveness * (T_out - sp.wet_bulb_C(T_out, rh_out))
    chi_sup = chi_out + sp.rho_cp(T_out) * (T_out - T_sup) / LATENT_HEAT
    chi_sup = min(chi_sup, sat_vapour_density(T_sup))
    return cooler_on * act.cooler_flow_m3h / 3600.0, T_sup, chi_sup


# ---------------------------------------------------------------- radiation
def sky_temperature_C(T_out: float, cloud_frac: float) -> float:
    """Effective sky temperature: Swinbank (1963) clear sky, cloud-weighted toward the air temperature."""
    Tk = T_out + 273.15
    T_clear4 = (0.0552 * Tk ** 1.5) ** 4
    c = min(max(cloud_frac, 0.0), 1.0)
    return ((1.0 - 0.84 * c) * T_clear4 + 0.84 * c * Tk ** 4) ** 0.25 - 273.15


def lamp_radiant_W(act, light_on: float) -> float:
    """Photon (PAR) power the lamp emits, W; the rest of its electrical power heats the air."""
    return light_on * act.lamp_power_W * act.lamp_efficacy_umol_J / UMOL_PER_J_PAR


# ---------------------------------------------------------------- canopy transpiration
def boundary_resistance(leaf_dim_m: float, air_speed: float) -> float:
    """Leaf boundary-layer resistance, s/m (Stanghellini 1987, mixed convection, |Tleaf-Tair| ~ 1 K)."""
    return 1174.0 * math.sqrt(leaf_dim_m) / (leaf_dim_m * 1.0 + 207.0 * air_speed * air_speed) ** 0.25


def stomatal_resistance(c, R_leaf_W_m2: float, co2_ppm: float, vpd: float, light: bool) -> float:
    """Stomatal resistance, s/m (Stanghellini 1987 as parameterised by Vanthoor 2011)."""
    rf_R = (R_leaf_W_m2 + 4.30) / (R_leaf_W_m2 + 0.54)
    if light:
        rf_co2 = min(1.0 + 6.08e-7 * (co2_ppm - 200.0) ** 2, 1.5)
        rf_vpd = min(1.0 + 4.3 * vpd * vpd, 5.8)
    else:
        rf_co2 = 1.0
        rf_vpd = min(1.0 + 5.2 * vpd * vpd, 5.8)
    return c.rs_min_s_m * rf_R * rf_co2 * rf_vpd


def transpiration(c, sp, LAI: float, R_abs_W_m2: float, T: float, vpd: float, co2_ppm: float, air_speed: float):
    """Penman-Monteith canopy transpiration (Stanghellini form), per m2 of crop.

    Returns (E kg/m2/s, latent W/m2, r_s, r_b). ``R_abs_W_m2`` is the short-wave
    radiation the canopy absorbs; energy not used to transpire heats the air.
    """
    if LAI <= 1e-6:
        return 0.0, 0.0, 0.0, 0.0
    LAI = min(LAI, c.lai_max_transp)
    r_b = boundary_resistance(c.leaf_dimension_m, air_speed)
    r_s = stomatal_resistance(c, R_abs_W_m2 / (2.0 * LAI), co2_ppm, vpd, R_abs_W_m2 > 5.0)
    delta = sat_slope_kPa_K(T)
    g = sp.gamma_kPa_K
    LE = (delta * R_abs_W_m2 + 2.0 * LAI * sp.rho_cp(T) * vpd / r_b) / (delta + g * (1.0 + r_s / r_b))
    LE = max(LE, 0.0)
    return LE / LATENT_HEAT, LE, r_s, r_b
