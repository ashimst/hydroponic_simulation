"""Greenhouse air: energy balance, absolute humidity, CO2, light. Pure functions, SI units."""
from __future__ import annotations

import math

RHO_AIR = 1.2            # kg/m3
CP_AIR = 1005.0          # J/(kg K)
LATENT_HEAT = 2.45e6     # J/kg water
PPM_TO_KG_M3 = 1.83e-6   # CO2 at ~20 C, 1 atm
PAR_FRACTION = 0.5       # PAR share of global solar radiation


def sat_vapour_pressure_kPa(T: float) -> float:
    return 0.6108 * math.exp(17.27 * T / (T + 237.3))


def sat_vapour_density(T: float) -> float:
    """Saturated water vapour density, kg/m3."""
    return 2.1668e-3 * 1000.0 * sat_vapour_pressure_kPa(T) / (T + 273.15)


def vapour_density(T: float, rh_pct: float) -> float:
    return sat_vapour_density(T) * rh_pct / 100.0


def relative_humidity(T: float, chi: float) -> float:
    return 100.0 * chi / sat_vapour_density(T)


def vpd_kPa(T: float, chi: float) -> float:
    rh = min(relative_humidity(T, chi), 100.0)
    return sat_vapour_pressure_kPa(T) * (1.0 - rh / 100.0)


def ventilation_m3_s(gh, act, inlet_on: float, exhaust_on: float) -> float:
    """Air exchange: infiltration plus fans (balanced pair, or one pressure-limited fan)."""
    infiltration = gh.infiltration_ach * gh.volume_m3 / 3600.0
    n_on = inlet_on + exhaust_on
    if n_on >= 2:
        fans = act.fan_flow_m3h
    elif n_on >= 1:
        fans = act.fan_flow_m3h * act.single_fan_efficiency
    else:
        fans = 0.0
    return infiltration + fans / 3600.0


def wet_bulb_C(T: float, rh_pct: float) -> float:
    """Wet-bulb temperature (Stull 2011, valid ~5-99 %RH, -20..50 C)."""
    rh = min(max(rh_pct, 5.0), 99.0)
    return (T * math.atan(0.151977 * math.sqrt(rh + 8.313659)) + math.atan(T + rh)
            - math.atan(rh - 1.676331) + 0.00391838 * rh ** 1.5 * math.atan(0.023101 * rh) - 4.686035)


def cooler_supply(act, cooler_on: float, T_out: float, rh_out: float):
    """Evaporative cooler: (supply flow m3/s, supply T C, supply vapour density kg/m3).

    The pad cools outside air toward its wet bulb; the sensible heat removed goes
    into evaporating water (adiabatic), which is added to the supply air.
    """
    if cooler_on <= 0.0:
        return 0.0, T_out, vapour_density(T_out, rh_out)
    chi_out = vapour_density(T_out, rh_out)
    T_sup = T_out - act.cooler_effectiveness * (T_out - wet_bulb_C(T_out, rh_out))
    chi_sup = chi_out + RHO_AIR * CP_AIR * (T_out - T_sup) / LATENT_HEAT
    chi_sup = min(chi_sup, sat_vapour_density(T_sup))
    return cooler_on * act.cooler_flow_m3h / 3600.0, T_sup, chi_sup


def canopy_par(gh, act, solar_W_m2: float, light_on: float) -> float:
    """PAR at the crop (W/m2): transmitted sunlight plus the grow lamp."""
    return solar_W_m2 * gh.transmissivity * PAR_FRACTION + light_on * act.lamp_par_W_m2


def air_derivatives(gh, act, T, chi, co2, T_out, chi_out, co2_out, solar_W_m2,
                    heater_on, light_on, Q_vent, transp_kg_s, latent_kg_s, co2_uptake_kg_s,
                    cooler=(0.0, 0.0, 0.0)):
    """Return (dT/dt [K/s], dchi/dt [kg/m3/s], dco2/dt [kg/m3/s]).

    ``transp_kg_s`` is total vapour added by the crop; ``latent_kg_s`` the part
    whose evaporation energy is drawn from the air (the radiation-driven part is
    already excluded from ``solar_to_air_fraction``). ``cooler`` is
    ``cooler_supply(...)``: an extra inflow at the pad's supply temperature and
    humidity (the same volume leaves at the inside state).
    """
    Q_c, T_sup, chi_sup = cooler
    q_solar = solar_W_m2 * gh.transmissivity * gh.floor_area_m2 * gh.solar_to_air_fraction
    q_lamp = light_on * act.lamp_power_W
    q_heater = heater_on * act.heater_power_W
    q_cover = gh.cover_U_W_m2K * gh.cover_area_m2 * (T_out - T)
    q_vent = RHO_AIR * CP_AIR * Q_vent * (T_out - T)
    q_latent = -LATENT_HEAT * latent_kg_s
    q_cooler = RHO_AIR * CP_AIR * Q_c * (T_sup - T)
    dT = (q_solar + q_lamp + q_heater + q_cover + q_vent + q_latent + q_cooler) / gh.heat_capacity_J_K

    # Condensation on the cover, which sits between inside and outside temperature
    T_cover = 0.5 * (T + T_out)
    condensation = gh.condensation_rate * gh.cover_area_m2 * max(0.0, chi - sat_vapour_density(T_cover))
    dchi = (transp_kg_s - Q_vent * (chi - chi_out) + Q_c * (chi_sup - chi) - condensation) / gh.volume_m3

    dco2 = (-co2_uptake_kg_s - (Q_vent + Q_c) * (co2 - co2_out)) / gh.volume_m3
    return dT, dchi, dco2
