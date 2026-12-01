"""State vector, coupled derivatives and the RK4 integrator for the simulator."""
from __future__ import annotations

import math

from . import climate, crop, reservoir

# State layout
T_AIR, CHI, CO2, NSDW, SDW, VOL, NEC, PH, T_WATER, HEALTH, GREEN = range(11)
STATE_NAMES = ["T_air", "chi", "co2", "X_nsdw", "X_sdw", "volume_L", "N_ec", "pH",
               "T_water", "health", "greenness"]

# Hard physical bounds applied after every sub-step
BOUNDS = [(-10.0, 60.0), (0.0, 0.08), (0.0, 0.01), (0.0, 1.0), (1e-6, 1.0),
          (0.0, 1e4), (0.0, 1e4), (2.0, 11.0), (0.0, 45.0), (0.0, 1.0), (0.0, 1.0)]

# Controls held over a step (pulses are applied separately)
INLET, EXHAUST, LIGHT, HEATER, COOLER = range(5)     # held (whole-step) controls


def derivatives(cfg, x, held, weather, co2_out_kg):
    """Return (dx/dt, diagnostics) for state ``x`` under held controls.

    ``weather`` is (T_out C, RH_out %, solar W/m2).
    """
    gh, act, res, c = cfg.greenhouse, cfg.actuators, cfg.reservoir, cfg.crop
    T, chi, co2 = x[T_AIR], x[CHI], x[CO2]
    T_out, rh_out, solar = weather
    chi_out = climate.vapour_density(T_out, rh_out)
    chi_sat = climate.sat_vapour_density(T)
    rh = min(100.0 * chi / chi_sat, 100.0)
    vpd = climate.sat_vapour_pressure_kPa(T) * (1.0 - rh / 100.0)
    par = climate.canopy_par(gh, act, solar, held[LIGHT])
    EC = x[NEC] / max(x[VOL], 1.0)

    rz = crop.root_zone_factors(c, res, x[PH], EC, x[T_WATER], x[VOL])
    f_root = rz["ph"] * rz["ec"] * rz["water_temp"] * rz["volume"]
    multiplier = f_root * (0.3 + 0.7 * x[HEALTH])

    dnsdw, dsdw, co2_up = crop.growth(c, x[NSDW], x[SDW], par, co2, T, multiplier)
    E_total, E_vpd = crop.transpiration(c, x[SDW], par, T, chi, chi_sat)
    E_total *= rz["volume"]  # dry roots can't transpire
    E_vpd *= rz["volume"]
    area = c.crop_area_m2

    Q = climate.ventilation_m3_s(gh, act, held[INLET], held[EXHAUST])
    cooler = climate.cooler_supply(act, held[COOLER], T_out, rh_out)
    dT, dchi, dco2 = climate.air_derivatives(
        gh, act, T, chi, co2, T_out, chi_out, co2_out_kg, solar,
        held[HEATER], held[LIGHT], Q, E_total * area, E_vpd * area, co2_up * area, cooler)

    sdw_growth_g_s = dsdw * area * 1000.0
    dV, dN, dpH, dTw = reservoir.derivatives(
        res, c, x[VOL], x[NEC], x[PH], x[T_WATER], T, E_total * area, sdw_growth_g_s)

    stress, stress_parts = crop.stress_level(x[PH], EC, x[T_WATER], rz["volume"], T, vpd, rh)
    dH = crop.health_rate(c, x[HEALTH], stress)
    dG = crop.greenness_rate(c, x[GREEN], x[HEALTH], EC)

    dx = [dT, dchi, dco2, dnsdw, dsdw, dV, dN, dpH, dTw, dH, dG]
    diag = {"rh": rh, "vpd": vpd, "par": par, "EC": EC, "f_root": f_root, "root_zone": rz,
            "stress": stress, "stress_parts": stress_parts, "ventilation_m3_h": (Q + cooler[0]) * 3600.0,
            "cooler_supply_C": cooler[1],
            "cooler_water_L_h": cooler[0] * max(cooler[2] - chi_out, 0.0) * 3600.0,   # kg water = L
            "transpiration_L_h": E_total * area * 3600.0}
    return dx, diag


def _clip(x):
    return [min(max(v, lo), hi) for v, (lo, hi) in zip(x, BOUNDS)]


def integrate(cfg, x, held, weather_fn, t0_h, dt_s, co2_out_kg):
    """Advance ``x`` by ``dt_s`` seconds with RK4 sub-steps. ``weather_fn(t_h)``."""
    n = max(1, round(dt_s / cfg.sim.substep_s))
    # Air-exchange stiffness: keep (flow / volume) x substep <= 2 (RK4 is stable to ~2.8)
    # when the evaporative cooler (about one air change a minute) is running.
    gh, act = cfg.greenhouse, cfg.actuators
    flow = climate.ventilation_m3_s(gh, act, held[INLET], held[EXHAUST]) + held[COOLER] * act.cooler_flow_m3h / 3600.0
    n = max(n, math.ceil(dt_s * flow / gh.volume_m3 / 2.0))
    h = dt_s / n
    for k in range(n):
        t = t0_h + k * h / 3600.0
        w0, wm, w1 = weather_fn(t), weather_fn(t + h / 7200.0), weather_fn(t + h / 3600.0)
        k1, _ = derivatives(cfg, x, held, w0, co2_out_kg)
        k2, _ = derivatives(cfg, [a + 0.5 * h * b for a, b in zip(x, k1)], held, wm, co2_out_kg)
        k3, _ = derivatives(cfg, [a + 0.5 * h * b for a, b in zip(x, k2)], held, wm, co2_out_kg)
        k4, _ = derivatives(cfg, [a + h * b for a, b in zip(x, k3)], held, w1, co2_out_kg)
        x = _clip([a + h / 6.0 * (b1 + 2 * b2 + 2 * b3 + b4)
                   for a, b1, b2, b3, b4 in zip(x, k1, k2, k3, k4)])
    return x
